from __future__ import annotations

from pathlib import Path
import pandas as pd

from agent_trading_lab.common.config import resolve_project_path
from agent_trading_lab.common.market_schema import normalize_symbol
from agent_trading_lab.features.technical import feature_path

CONTEXT_COLUMNS = [
    "timestamp", "close", "return_1", "return_3", "return_6", "ema_fast", "ema_slow",
    "macd", "macd_signal", "macd_hist", "rsi", "bb_position", "atr_pct", "adx",
    "kama_distance_pct", "volatility", "volatility_regime", "volume_zscore",
    "volume_surge", "breakout_direction", "trend_state", "data_quality_state",
    "ladder_bias", "ladder_price_zone", "ladder_structure", "ladder_ema100_200_regime",
    "ladder_fast_width_pct", "ladder_slow_width_pct", "ladder_fast_mid_slope_6",
    "ladder_slow_mid_slope_6", "ladder_distance_to_fast_upper_pct",
    "ladder_distance_to_fast_lower_pct", "ladder_distance_to_slow_upper_pct",
    "ladder_distance_to_slow_lower_pct", "ladder_distance_to_ema100_pct",
    "ladder_distance_to_ema200_pct", "ladder_uptrend", "ladder_downtrend",
]


def aligned_feature_path(config: dict, symbol: str, base_timeframe: str, context_timeframe: str) -> Path:
    base = resolve_project_path(config["outputs"].get("aligned_features_dir", "data/features/aligned"))
    return base / f"base_timeframe={base_timeframe}" / f"context_timeframe={context_timeframe}" / f"symbol={symbol}" / "aligned.parquet"


def build_aligned_features(config: dict, base_timeframe: str = "1h", context_timeframe: str = "4h") -> list[Path]:
    source = config["source"]["market_csv"]
    outputs: list[Path] = []
    if base_timeframe not in source["timeframes"] or context_timeframe not in source["timeframes"]:
        return outputs
    for source_symbol in source["symbols"]:
        symbol = normalize_symbol(source_symbol)
        base = pd.read_parquet(feature_path(config, symbol, base_timeframe)).sort_values("timestamp")
        context = pd.read_parquet(feature_path(config, symbol, context_timeframe)).sort_values("timestamp")
        keep = [c for c in CONTEXT_COLUMNS if c in context.columns]
        context = context[keep].rename(columns={c: f"context_{context_timeframe}_{c}" for c in keep if c != "timestamp"})
        aligned = pd.merge_asof(
            base.sort_values("timestamp"),
            context.rename(columns={"timestamp": "context_timestamp"}).sort_values("context_timestamp"),
            left_on="timestamp",
            right_on="context_timestamp",
            direction="backward",
        )
        out = aligned_feature_path(config, symbol, base_timeframe, context_timeframe)
        out.parent.mkdir(parents=True, exist_ok=True)
        aligned.to_parquet(out, index=False)
        outputs.append(out)
    return outputs
