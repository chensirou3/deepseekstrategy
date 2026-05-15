from __future__ import annotations

from pathlib import Path
import json
from typing import Any
import pandas as pd

from agent_trading_lab.common.config import resolve_project_path
from agent_trading_lab.common.market_schema import normalize_symbol
from agent_trading_lab.features.technical import feature_path
from agent_trading_lab.events.processor import event_aligned_path

STATE_FEATURES = [
    "close", "return_1", "return_3", "return_6", "return_12", "log_return_1", "return_zscore",
    "sma_fast", "sma_slow", "ema_fast", "ema_slow", "ema_fast_slope_6", "ema_slow_slope_6",
    "macd", "macd_signal", "macd_hist", "macd_hist_slope_3",
    "rsi", "rsi_zone", "bb_upper", "bb_mid", "bb_lower", "bb_width_pct", "bb_position",
    "atr", "atr_pct", "plus_di", "minus_di", "adx", "kama", "kama_distance_pct", "price_above_kama",
    "volatility", "volatility_regime", "volume_zscore", "volume_surge",
    "rolling_resistance", "rolling_support", "distance_to_resistance_pct", "distance_to_support_pct",
    "breakout_up", "breakout_down", "breakout_direction", "trend_state", "data_quality_state",
    "gap_from_previous_seconds", "is_gap_from_previous", "tradable_after_gap",
]

EVENT_FEATURES = [
    "event_count_1d", "event_count_7d", "days_since_latest_event", "latest_event_type",
    "latest_event_importance", "event_context_asof", "global_sentiment_score",
    "global_retail_volume_ratio", "spy_sentiment_signal", "macro_interest_rate",
    "macro_gdp_growth", "econ_eur_gdp", "econ_us_gdp", "econ_eur_interest",
    "econ_us_interest", "econ_eur_pmi", "econ_us_pmi",
]


def _event_row_to_dict(row: pd.Series | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {k: _clean_value(row[k]) for k in EVENT_FEATURES if k in row.index}


def _clean_value(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        item = value.item()
        if isinstance(item, pd.Timestamp):
            return item.isoformat()
        return item
    return value


def _row_to_dict(row: pd.Series) -> dict[str, Any]:
    return {k: _clean_value(row[k]) for k in STATE_FEATURES if k in row.index}


def build_latest_state(config: dict) -> Path:
    source = config["source"]["market_csv"]
    include_events = bool(config.get("state", {}).get("include_events", True))
    symbols = [normalize_symbol(s) for s in source["symbols"]]
    primary_tf = "1h" if "1h" in source["timeframes"] else source["timeframes"][0]
    context_tf = "4h" if "4h" in source["timeframes"] else primary_tf
    state = {
        "schema_version": "0.1",
        "mode": "research_state_sample",
        "primary_timeframe": primary_tf,
        "context_timeframe": context_tf,
        "symbols": {},
        "notes": [
            "This is a compact agent-readable state sample.",
            "It is generated from processed bars and leak-safe rolling features.",
        ],
    }
    latest_ts = None
    for symbol in symbols:
        primary = pd.read_parquet(feature_path(config, symbol, primary_tf)).dropna(subset=["ema_slow", "macd_signal", "rsi", "atr"])
        if primary.empty:
            continue
        last = primary.iloc[-1]
        ts = pd.Timestamp(last["timestamp"])
        latest_ts = max(latest_ts, ts) if latest_ts is not None else ts
        context_row = None
        event_context_row = None
        if context_tf != primary_tf:
            context = pd.read_parquet(feature_path(config, symbol, context_tf)).dropna(subset=["ema_slow", "macd_signal", "rsi", "atr"])
            context = context[pd.to_datetime(context["timestamp"], utc=True) <= ts]
            if not context.empty:
                context_row = context.iloc[-1]
        event_path = event_aligned_path(config, symbol, primary_tf)
        if include_events and event_path.exists():
            events = pd.read_parquet(event_path)
            events = events[pd.to_datetime(events["timestamp"], utc=True) <= ts]
            if not events.empty:
                event_context_row = events.iloc[-1]
        state["symbols"][symbol] = {
            "timestamp": ts.isoformat(),
            "market": {
                "open": _clean_value(last["open"]),
                "high": _clean_value(last["high"]),
                "low": _clean_value(last["low"]),
                "close": _clean_value(last["close"]),
                "volume": _clean_value(last["volume"]),
            },
            "technical": _row_to_dict(last),
            "context_technical": _row_to_dict(context_row) if context_row is not None else None,
            "events": _event_row_to_dict(event_context_row) if include_events else None,
            "portfolio_stub": {
                "position_size": 0,
                "cash_available": None,
                "risk_budget": None,
            },
        }
    state["generated_at_data_time"] = latest_ts.isoformat() if latest_ts is not None else None
    out_dir = resolve_project_path(config["outputs"]["state_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "latest_state.json"
    out.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return out
