from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
import requests


PROJECT_ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
RUNTIME_DIR = PROJECT_ROOT / "live_runtime"
LOG_DIR = PROJECT_ROOT / "live_logs"
NEWS_DIR = RUNTIME_DIR / "news"
MACRO_DIR = RUNTIME_DIR / "macro"


SYMBOL_MAP = {
    "AUDUSD": "AUDUSDm",
    "BTCUSD": "BTCUSDm",
    "ETHUSD": "ETHUSDm",
    "EURUSD": "EURUSDm",
    "GBPUSD": "GBPUSDm",
    "NZDUSD": "NZDUSDm",
    "USDCAD": "USDCADm",
    "USDCHF": "USDCHFm",
    "USDJPY": "USDJPYm",
    "XAGUSD": "XAGUSDm",
    "XAUUSD": "XAUUSDm",
}

TIMEFRAMES = {
    "15m": mt5.TIMEFRAME_M15,
    "1h": mt5.TIMEFRAME_H1,
    "4h": mt5.TIMEFRAME_H4,
    "1d": mt5.TIMEFRAME_D1,
}


FEATURE_PARAMS = {
    "ema_fast": 12,
    "ema_slow": 26,
    "macd_signal": 9,
    "rsi_window": 14,
    "bb_window": 20,
    "bb_std": 2.0,
    "atr_window": 14,
    "volatility_window": 24,
    "volume_zscore_window": 48,
    "breakout_window": 20,
    "ladder_fast": 25,
    "ladder_slow": 90,
}


RISK_CONFIG = {
    "max_position_fraction": 0.20,
    "max_total_exposure_fraction": 1.00,
    "min_confidence_for_entry": 0.70,
    "max_atr_pct_for_entry": 0.08,
    "allow_short": True,
    "min_position_change_fraction": 0.05,
}

DEEPSEEK_MAX_ATTEMPTS = 3
DEEPSEEK_MAX_TOKENS = 12000
DEEPSEEK_TIMEOUT_SECONDS = 300
DECISION_TIMEFRAME = "1h"
NEWS_REFRESH_SECONDS = 3600
NEWS_LOOKBACK_HOURS = 48
NEWS_MAX_ITEMS = 40
MACRO_REFRESH_SECONDS = 3600


class DeepSeekDecisionError(RuntimeError):
    def __init__(self, message: str, diagnostics: dict[str, Any] | None = None):
        super().__init__(message)
        self.diagnostics = diagnostics or {}


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip().lstrip("\ufeff"), value.strip().strip('"').strip("'"))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(jsonable(row), ensure_ascii=False) + "\n")


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [jsonable(v) for v in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "item"):
        return jsonable(value.item())
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def rates_to_frame(rates: Any, symbol: str, timeframe: str) -> pd.DataFrame:
    frame = pd.DataFrame(rates)
    if frame.empty:
        return frame
    frame["timestamp"] = pd.to_datetime(frame["time"], unit="s", utc=True)
    frame["symbol"] = symbol
    frame["timeframe"] = timeframe
    frame = frame.rename(columns={"tick_volume": "volume"})
    keep = ["timestamp", "symbol", "timeframe", "open", "high", "low", "close", "volume", "spread"]
    return frame[[col for col in keep if col in frame.columns]].copy()


def fetch_rates(symbol: str, timeframe: str, count: int) -> pd.DataFrame:
    rates = mt5.copy_rates_from_pos(symbol, TIMEFRAMES[timeframe], 0, count)
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"MT5 returned no rates for {symbol} {timeframe}: {mt5.last_error()}")
    return rates_to_frame(rates, symbol, timeframe)


def closed_frame(symbol: str, timeframe: str, count: int) -> pd.DataFrame:
    frame = fetch_rates(symbol, timeframe, count + 1)
    if len(frame) < count + 1:
        raise RuntimeError(f"Not enough bars for {symbol} {timeframe}: {len(frame)}")
    return frame.iloc[:-1].reset_index(drop=True)


def rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def true_range(frame: pd.DataFrame) -> pd.Series:
    prev_close = frame["close"].shift(1)
    return pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - prev_close).abs(),
            (frame["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def atr(frame: pd.DataFrame, window: int) -> pd.Series:
    return true_range(frame).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()


def adx(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    high = frame["high"]
    low = frame["low"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=frame.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=frame.index)
    atr_series = atr(frame, window)
    plus_di = 100 * plus_dm.ewm(alpha=1 / window, adjust=False, min_periods=window).mean() / atr_series.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / window, adjust=False, min_periods=window).mean() / atr_series.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_series = dx.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    return pd.DataFrame({"plus_di": plus_di, "minus_di": minus_di, "adx": adx_series})


def kama(close: pd.Series, er_window: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    change = (close - close.shift(er_window)).abs()
    volatility = close.diff().abs().rolling(er_window, min_periods=er_window).sum()
    efficiency = change / volatility.replace(0, np.nan)
    fast_sc = 2 / (fast + 1)
    slow_sc = 2 / (slow + 1)
    smoothing = (efficiency * (fast_sc - slow_sc) + slow_sc) ** 2
    values = np.full(len(close), np.nan, dtype=float)
    close_values = close.to_numpy(dtype=float)
    smoothing_values = smoothing.to_numpy(dtype=float)
    valid = np.where(~np.isnan(smoothing_values))[0]
    if len(valid) == 0:
        return pd.Series(values, index=close.index)
    start = int(valid[0])
    values[start] = close_values[start]
    for index in range(start + 1, len(close_values)):
        if np.isnan(smoothing_values[index]):
            values[index] = values[index - 1]
        else:
            values[index] = values[index - 1] + smoothing_values[index] * (close_values[index] - values[index - 1])
    return pd.Series(values, index=close.index)


def rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window=window, min_periods=window).mean()
    std = series.rolling(window=window, min_periods=window).std()
    return (series - mean) / std.replace(0, np.nan)


def volatility_regime(volatility: pd.Series, window: int = 500) -> pd.Series:
    low = volatility.rolling(window=window, min_periods=min(100, window)).quantile(0.33)
    high = volatility.rolling(window=window, min_periods=min(100, window)).quantile(0.66)
    return pd.Series(np.select([volatility <= low, volatility >= high], ["low", "high"], default="normal"), index=volatility.index)


def compute_features(frame: pd.DataFrame) -> pd.DataFrame:
    params = FEATURE_PARAMS
    frame = frame.sort_values("timestamp").reset_index(drop=True).copy()
    close = frame["close"]
    high = frame["high"]
    low = frame["low"]
    volume = frame["volume"]
    ema_fast = close.ewm(span=params["ema_fast"], adjust=False, min_periods=params["ema_fast"]).mean()
    ema_slow = close.ewm(span=params["ema_slow"], adjust=False, min_periods=params["ema_slow"]).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=params["macd_signal"], adjust=False, min_periods=params["macd_signal"]).mean()
    ladder_fast_len = int(params.get("ladder_fast", 25))
    ladder_slow_len = int(params.get("ladder_slow", 90))
    ladder_fast_upper = high.ewm(span=ladder_fast_len, adjust=False, min_periods=ladder_fast_len).mean()
    ladder_fast_lower = low.ewm(span=ladder_fast_len, adjust=False, min_periods=ladder_fast_len).mean()
    ladder_slow_upper = high.ewm(span=ladder_slow_len, adjust=False, min_periods=ladder_slow_len).mean()
    ladder_slow_lower = low.ewm(span=ladder_slow_len, adjust=False, min_periods=ladder_slow_len).mean()
    ladder_ema100 = close.ewm(span=100, adjust=False, min_periods=100).mean()
    ladder_ema200 = close.ewm(span=200, adjust=False, min_periods=200).mean()
    bb_mid = close.rolling(window=params["bb_window"], min_periods=params["bb_window"]).mean()
    bb_std = close.rolling(window=params["bb_window"], min_periods=params["bb_window"]).std()
    bb_upper = bb_mid + params["bb_std"] * bb_std
    bb_lower = bb_mid - params["bb_std"] * bb_std
    prior_high = high.rolling(window=params["breakout_window"], min_periods=params["breakout_window"]).max().shift(1)
    prior_low = low.rolling(window=params["breakout_window"], min_periods=params["breakout_window"]).min().shift(1)
    out = frame.copy()
    out["return_1"] = close.pct_change(1)
    out["return_3"] = close.pct_change(3)
    out["return_6"] = close.pct_change(6)
    out["return_12"] = close.pct_change(12)
    out["log_return_1"] = np.log(close / close.shift(1))
    out["return_zscore"] = rolling_zscore(out["return_1"], params["volatility_window"])
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["ema_fast_slope_6"] = ema_fast.pct_change(6)
    out["ema_slow_slope_6"] = ema_slow.pct_change(6)
    out["ladder_fast_upper"] = ladder_fast_upper
    out["ladder_fast_lower"] = ladder_fast_lower
    out["ladder_slow_upper"] = ladder_slow_upper
    out["ladder_slow_lower"] = ladder_slow_lower
    out["ladder_ema100"] = ladder_ema100
    out["ladder_ema200"] = ladder_ema200
    out["ladder_fast_width_pct"] = (ladder_fast_upper - ladder_fast_lower) / close.replace(0, np.nan)
    out["ladder_slow_width_pct"] = (ladder_slow_upper - ladder_slow_lower) / close.replace(0, np.nan)
    out["ladder_fast_mid"] = (ladder_fast_upper + ladder_fast_lower) / 2.0
    out["ladder_slow_mid"] = (ladder_slow_upper + ladder_slow_lower) / 2.0
    out["ladder_fast_mid_slope_6"] = out["ladder_fast_mid"].pct_change(6)
    out["ladder_slow_mid_slope_6"] = out["ladder_slow_mid"].pct_change(6)
    out["ladder_distance_to_fast_upper_pct"] = close / ladder_fast_upper.replace(0, np.nan) - 1
    out["ladder_distance_to_fast_lower_pct"] = close / ladder_fast_lower.replace(0, np.nan) - 1
    out["ladder_distance_to_slow_upper_pct"] = close / ladder_slow_upper.replace(0, np.nan) - 1
    out["ladder_distance_to_slow_lower_pct"] = close / ladder_slow_lower.replace(0, np.nan) - 1
    out["ladder_distance_to_ema100_pct"] = close / ladder_ema100.replace(0, np.nan) - 1
    out["ladder_distance_to_ema200_pct"] = close / ladder_ema200.replace(0, np.nan) - 1
    out["ladder_uptrend"] = (close > ladder_fast_upper) & (close > ladder_slow_upper)
    out["ladder_downtrend"] = (close < ladder_fast_lower) & (close < ladder_slow_lower)
    out["ladder_price_zone"] = pd.Series(
        np.select(
            [
                out["ladder_uptrend"],
                out["ladder_downtrend"],
                close.between(ladder_fast_lower, ladder_fast_upper),
                close.between(ladder_slow_lower, ladder_slow_upper),
            ],
            ["above_both_bands", "below_both_bands", "inside_fast_band", "inside_slow_band"],
            default="between_bands",
        ),
        index=out.index,
    )
    out["ladder_bias"] = pd.Series(
        np.select(
            [
                out["ladder_uptrend"] & (out["ladder_fast_mid_slope_6"] > 0) & (out["ladder_slow_mid_slope_6"] > 0),
                out["ladder_downtrend"] & (out["ladder_fast_mid_slope_6"] < 0) & (out["ladder_slow_mid_slope_6"] < 0),
                close > ladder_slow_upper,
                close < ladder_slow_lower,
            ],
            ["strong_bullish", "strong_bearish", "bullish", "bearish"],
            default="neutral",
        ),
        index=out.index,
    )
    out["ladder_ema100_200_regime"] = pd.Series(
        np.select([ladder_ema100 > ladder_ema200, ladder_ema100 < ladder_ema200], ["ema100_above_ema200", "ema100_below_ema200"], default="unknown"),
        index=out.index,
    )
    out["ladder_structure"] = pd.Series(
        np.select(
            [
                out["ladder_uptrend"] & (close > ladder_ema100) & (ladder_ema100 > ladder_ema200),
                out["ladder_downtrend"] & (close < ladder_ema100) & (ladder_ema100 < ladder_ema200),
                out["ladder_fast_width_pct"] > out["ladder_slow_width_pct"],
            ],
            ["bullish_ladder_alignment", "bearish_ladder_alignment", "fast_band_expanding"],
            default="mixed_or_range",
        ),
        index=out.index,
    )
    out["macd"] = macd
    out["macd_signal"] = macd_signal
    out["macd_hist"] = macd - macd_signal
    out["macd_hist_slope_3"] = out["macd_hist"].diff(3)
    out["rsi"] = rsi(close, params["rsi_window"])
    out["rsi_zone"] = pd.Series(
        np.select(
            [
                out["rsi"] < 30,
                out["rsi"].between(30, 45),
                out["rsi"].between(45, 55),
                out["rsi"].between(55, 70),
                out["rsi"] > 70,
            ],
            ["oversold", "weak", "neutral", "strong", "overbought"],
            default="unknown",
        ),
        index=out.index,
    )
    out["bb_mid"] = bb_mid
    out["bb_upper"] = bb_upper
    out["bb_lower"] = bb_lower
    out["bb_width_pct"] = (bb_upper - bb_lower) / close.replace(0, np.nan)
    out["bb_position"] = (close - bb_lower) / (bb_upper - bb_lower).replace(0, np.nan)
    out["atr"] = atr(frame, params["atr_window"])
    out["atr_pct"] = out["atr"] / close.replace(0, np.nan)
    adx_frame = adx(frame, params["atr_window"])
    out["plus_di"] = adx_frame["plus_di"]
    out["minus_di"] = adx_frame["minus_di"]
    out["adx"] = adx_frame["adx"]
    out["kama"] = kama(close)
    out["kama_distance_pct"] = close / out["kama"].replace(0, np.nan) - 1
    out["price_above_kama"] = close > out["kama"]
    out["volatility"] = out["return_1"].rolling(window=params["volatility_window"], min_periods=params["volatility_window"]).std()
    out["volatility_regime"] = volatility_regime(out["volatility"])
    vol_mean = volume.rolling(window=params["volume_zscore_window"], min_periods=params["volume_zscore_window"]).mean()
    vol_std = volume.rolling(window=params["volume_zscore_window"], min_periods=params["volume_zscore_window"]).std()
    out["volume_zscore"] = (volume - vol_mean) / vol_std.replace(0, np.nan)
    out["volume_surge"] = out["volume_zscore"] > 2.0
    out["rolling_resistance"] = prior_high
    out["rolling_support"] = prior_low
    out["distance_to_resistance_pct"] = prior_high / close.replace(0, np.nan) - 1
    out["distance_to_support_pct"] = close / prior_low.replace(0, np.nan) - 1
    out["breakout_up"] = close > prior_high
    out["breakout_down"] = close < prior_low
    out["breakout_direction"] = pd.Series(np.select([out["breakout_up"], out["breakout_down"]], ["up", "down"], default="none"), index=out.index)
    out["trend_state"] = pd.Series(
        np.select(
            [
                (ema_fast > ema_slow) & (out["macd_hist"] > 0) & (close > out["kama"]),
                (ema_fast < ema_slow) & (out["macd_hist"] < 0) & (close < out["kama"]),
                out["adx"] < 18,
            ],
            ["bullish", "bearish", "range"],
            default="mixed",
        ),
        index=out.index,
    )
    out["data_quality_state"] = "normal"
    return out


def compact_row(row: pd.Series) -> dict[str, Any]:
    keys = [
        "timestamp", "open", "high", "low", "close", "volume", "spread",
        "return_1", "return_3", "return_6", "return_12", "return_zscore",
        "ema_fast", "ema_slow", "ema_fast_slope_6", "ema_slow_slope_6",
        "macd", "macd_signal", "macd_hist", "macd_hist_slope_3",
        "rsi", "rsi_zone", "bb_width_pct", "bb_position",
        "atr", "atr_pct", "plus_di", "minus_di", "adx",
        "kama_distance_pct", "price_above_kama", "volatility",
        "volatility_regime", "volume_zscore", "volume_surge",
        "rolling_resistance", "rolling_support",
        "distance_to_resistance_pct", "distance_to_support_pct",
        "breakout_direction", "trend_state", "data_quality_state",
        "ladder_bias", "ladder_price_zone", "ladder_structure", "ladder_ema100_200_regime",
        "ladder_fast_width_pct", "ladder_slow_width_pct", "ladder_fast_mid_slope_6",
        "ladder_slow_mid_slope_6", "ladder_distance_to_fast_upper_pct",
        "ladder_distance_to_fast_lower_pct", "ladder_distance_to_slow_upper_pct",
        "ladder_distance_to_slow_lower_pct", "ladder_distance_to_ema100_pct",
        "ladder_distance_to_ema200_pct", "ladder_uptrend", "ladder_downtrend",
    ]
    result = {}
    for key in keys:
        if key in row.index:
            result[key] = jsonable(row[key])
    return result


def compact_intrabar(frame: pd.DataFrame) -> list[dict[str, Any]]:
    keys = ["timestamp", "open", "high", "low", "close", "volume", "return_1", "macd_hist", "macd_hist_slope_3", "rsi", "bb_position", "atr_pct", "volume_zscore", "breakout_direction", "trend_state"]
    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        rows.append({key: jsonable(row[key]) for key in keys if key in row.index})
    return rows


def symbol_notional_usd(mt5_symbol: str, volume: float, price: float) -> float:
    info = mt5.symbol_info(mt5_symbol)
    if info is None:
        return 0.0
    clean = mt5_symbol.upper().removesuffix("M")
    contract = float(info.trade_contract_size)
    if clean.startswith("USD") and len(clean) == 6:
        return volume * contract
    return volume * contract * price


def current_position_fraction(mt5_symbol: str, equity: float) -> float:
    positions = mt5.positions_get(symbol=mt5_symbol) or []
    total = 0.0
    tick = mt5.symbol_info_tick(mt5_symbol)
    price = float(tick.bid or tick.ask) if tick else 0.0
    for position in positions:
        if position.type == mt5.POSITION_TYPE_BUY:
            total += symbol_notional_usd(mt5_symbol, position.volume, price)
        elif position.type == mt5.POSITION_TYPE_SELL:
            total -= symbol_notional_usd(mt5_symbol, position.volume, price)
    return total / equity if equity > 0 else 0.0


def total_exposure_fraction(symbols: list[str], equity: float) -> float:
    return sum(abs(current_position_fraction(symbol, equity)) for symbol in symbols)


def load_state(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {f"last_processed_{DECISION_TIMEFRAME}_open": None, "positions": {}, "cooldowns": {}}


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_av_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        try:
            return datetime.strptime(value, "%Y%m%dT%H%M").replace(tzinfo=timezone.utc)
        except ValueError:
            return None


def alpha_tickers_for_symbols(symbols: list[str]) -> str:
    tickers = {
        "FOREX:USD", "FOREX:EUR", "FOREX:GBP", "FOREX:JPY", "FOREX:CHF",
        "FOREX:AUD", "FOREX:NZD", "FOREX:CAD",
    }
    if "BTCUSD" in symbols:
        tickers.add("CRYPTO:BTC")
    if "ETHUSD" in symbols:
        tickers.add("CRYPTO:ETH")
    return ",".join(sorted(tickers))


def news_event_id(item: dict[str, Any]) -> str:
    basis = "|".join([
        str(item.get("url") or ""),
        str(item.get("title") or ""),
        str(item.get("time_published") or ""),
    ])
    return hashlib.sha256(basis.encode("utf-8", errors="ignore")).hexdigest()[:24]


def fetch_alpha_vantage_news(api_key: str, symbols: list[str], state: dict[str, Any]) -> list[dict[str, Any]]:
    cached = state.get("news_cache") or {}
    fetched_at = cached.get("fetched_at")
    if fetched_at:
        try:
            age = datetime.now(timezone.utc) - datetime.fromisoformat(fetched_at)
            if age.total_seconds() < NEWS_REFRESH_SECONDS and isinstance(cached.get("events"), list) and cached.get("events"):
                return cached["events"]
        except ValueError:
            pass

    query_specs: list[dict[str, str]] = [
        {"tickers": "FOREX:USD"},
        {"topics": "economy_monetary,financial_markets"},
    ]
    if "BTCUSD" in symbols:
        query_specs.append({"tickers": "CRYPTO:BTC"})
    if "ETHUSD" in symbols:
        query_specs.append({"tickers": "CRYPTO:ETH"})
    seen: set[str] = set()
    events: list[dict[str, Any]] = []
    cutoff = datetime.now(timezone.utc) - pd.Timedelta(hours=NEWS_LOOKBACK_HOURS)
    for spec in query_specs:
        params = {
            "function": "NEWS_SENTIMENT",
            "apikey": api_key,
            "sort": "LATEST",
            "limit": str(NEWS_MAX_ITEMS),
            **spec,
        }
        response = requests.get("https://www.alphavantage.co/query", params=params, timeout=60)
        response.raise_for_status()
        data = response.json()
        if data.get("Error Message") or data.get("Information") or data.get("Note"):
            append_jsonl(LOG_DIR / "mt5_news_memory_errors.jsonl", {
                "ts": utc_now(),
                "source": "alpha_vantage",
                "query": spec,
                "message": data.get("Error Message") or data.get("Information") or data.get("Note"),
            })
            continue
        for item in data.get("feed", []) or []:
            published = parse_av_time(item.get("time_published"))
            if published is None or published < cutoff:
                continue
            event_id = news_event_id(item)
            if event_id in seen:
                continue
            seen.add(event_id)
            ticker_sentiment = item.get("ticker_sentiment") or []
            topics = item.get("topics") or []
            try:
                score = float(item.get("overall_sentiment_score") or 0.0)
            except (TypeError, ValueError):
                score = 0.0
            try:
                relevance = max([float(t.get("relevance_score") or 0.0) for t in ticker_sentiment] + [0.25])
            except (TypeError, ValueError):
                relevance = 0.25
            age_hours = max(0.0, (datetime.now(timezone.utc) - published).total_seconds() / 3600)
            recency = max(0.15, 1.0 - age_hours / NEWS_LOOKBACK_HOURS)
            event = {
                "event_id": event_id,
                "published_at": published.isoformat(),
                "source": item.get("source"),
                "title": item.get("title"),
                "summary": item.get("summary"),
                "url": item.get("url"),
                "overall_sentiment_score": score,
                "overall_sentiment_label": item.get("overall_sentiment_label"),
                "ticker_sentiment": ticker_sentiment,
                "topics": topics,
                "importance": round(min(1.0, (abs(score) * 0.55 + relevance * 0.45) * recency), 4),
            }
            events.append(event)
            append_jsonl(NEWS_DIR / "alpha_vantage_news_events.jsonl", event)

    events = sorted(events, key=lambda row: (row.get("published_at") or ""), reverse=True)[:NEWS_MAX_ITEMS]
    state["news_cache"] = {"fetched_at": utc_now(), "events": events}
    return events


def symbol_news_bias(symbol: str, event: dict[str, Any]) -> tuple[float, float, str]:
    base = symbol[:3]
    quote = symbol[3:6]
    if symbol.startswith(("XAU", "XAG")):
        base = symbol[:3]
        quote = "USD"
    title_blob = f"{event.get('title') or ''} {event.get('summary') or ''}".lower()
    score_sum = 0.0
    relevance_sum = 0.0
    reasons: list[str] = []
    for ticker in event.get("ticker_sentiment") or []:
        raw_ticker = str(ticker.get("ticker") or "").upper()
        try:
            rel = float(ticker.get("relevance_score") or 0.0)
            sent = float(ticker.get("ticker_sentiment_score") or 0.0)
        except (TypeError, ValueError):
            continue
        asset = raw_ticker.split(":", 1)[-1]
        if asset == base:
            score_sum += sent * rel
            relevance_sum += rel
            reasons.append(f"{asset} sentiment affects base")
        elif asset == quote:
            score_sum -= sent * rel
            relevance_sum += rel
            reasons.append(f"{asset} sentiment affects quote")
        elif asset == "USD" and symbol.endswith("USD"):
            score_sum -= sent * rel
            relevance_sum += rel * 0.75
            reasons.append("USD macro affects USD-quoted asset")
    keyword_hits = {
        "BTCUSD": ["bitcoin", "btc", "crypto"],
        "ETHUSD": ["ethereum", "ether", "eth"],
        "XAUUSD": ["gold", "bullion", "xau"],
        "XAGUSD": ["silver", "xag"],
    }.get(symbol, [])
    if any(word in title_blob for word in keyword_hits):
        try:
            sent = float(event.get("overall_sentiment_score") or 0.0)
        except (TypeError, ValueError):
            sent = 0.0
        score_sum += sent * 0.5
        relevance_sum += 0.5
        reasons.append("keyword match")
    if relevance_sum <= 0:
        return 0.0, 0.0, ""
    return score_sum / relevance_sum, min(1.0, relevance_sum), "; ".join(reasons[:3])


def build_news_snapshot(symbols: list[str], state: dict[str, Any], api_key: str | None) -> dict[str, Any]:
    if not api_key:
        return {
            "enabled": False,
            "as_of": utc_now(),
            "lookback_hours": NEWS_LOOKBACK_HOURS,
            "events": [],
            "symbol_news": {symbol: {"bias": 0.0, "confidence": 0.0, "items": []} for symbol in symbols},
        }
    try:
        events = fetch_alpha_vantage_news(api_key, symbols, state)
    except Exception as exc:
        append_jsonl(LOG_DIR / "mt5_news_memory_errors.jsonl", {"ts": utc_now(), "source": "alpha_vantage", "error": str(exc)})
        events = state.get("news_cache", {}).get("events", []) if isinstance(state.get("news_cache"), dict) else []

    symbol_news: dict[str, Any] = {}
    for symbol in symbols:
        scored: list[dict[str, Any]] = []
        weighted = 0.0
        weights = 0.0
        for event in events:
            bias, relevance, reason = symbol_news_bias(symbol, event)
            if relevance <= 0:
                continue
            importance = float(event.get("importance") or 0.0)
            weight = max(0.05, relevance * max(0.1, importance))
            weighted += bias * weight
            weights += weight
            scored.append({
                "event_id": event.get("event_id"),
                "published_at": event.get("published_at"),
                "title": event.get("title"),
                "source": event.get("source"),
                "bias": round(bias, 4),
                "importance": round(importance, 4),
                "reason": reason,
            })
        scored = sorted(scored, key=lambda row: (abs(row["bias"]) * row["importance"], row["published_at"] or ""), reverse=True)[:6]
        aggregate = weighted / weights if weights > 0 else 0.0
        symbol_news[symbol] = {
            "bias": round(max(-1.0, min(1.0, aggregate)), 4),
            "confidence": round(min(1.0, weights), 4),
            "items": scored,
        }

    snapshot = {
        "enabled": True,
        "as_of": utc_now(),
        "lookback_hours": NEWS_LOOKBACK_HOURS,
        "events": [
            {
                "event_id": event.get("event_id"),
                "published_at": event.get("published_at"),
                "source": event.get("source"),
                "title": event.get("title"),
                "summary": event.get("summary"),
                "overall_sentiment_score": event.get("overall_sentiment_score"),
                "overall_sentiment_label": event.get("overall_sentiment_label"),
                "importance": event.get("importance"),
                "topics": event.get("topics"),
            }
            for event in events[:NEWS_MAX_ITEMS]
        ],
        "symbol_news": symbol_news,
    }
    append_jsonl(LOG_DIR / "mt5_news_memory_snapshots.jsonl", snapshot)
    return snapshot


def latest_alpha_value(api_key: str, function: str, **params: str) -> dict[str, Any]:
    query = {"function": function, "apikey": api_key, **params}
    response = requests.get("https://www.alphavantage.co/query", params=query, timeout=45)
    response.raise_for_status()
    data = response.json()
    if data.get("Error Message") or data.get("Information") or data.get("Note"):
        return {
            "available": False,
            "source": "Alpha Vantage",
            "function": function,
            "params": params,
            "message": data.get("Error Message") or data.get("Information") or data.get("Note"),
        }
    series = data.get("data") or []
    latest = next((row for row in series if row.get("value") not in (None, ".", "")), None)
    previous = None
    if latest:
        previous = next((row for row in series[1:] if row.get("value") not in (None, ".", "")), None)
    try:
        latest_value = float(latest["value"]) if latest else None
        previous_value = float(previous["value"]) if previous else None
    except (TypeError, ValueError):
        latest_value = None
        previous_value = None
    return {
        "available": latest_value is not None,
        "source": "Alpha Vantage",
        "function": function,
        "name": data.get("name"),
        "unit": data.get("unit"),
        "interval": data.get("interval"),
        "date": latest.get("date") if latest else None,
        "value": latest_value,
        "previous_date": previous.get("date") if previous else None,
        "previous_value": previous_value,
        "change": round(latest_value - previous_value, 6) if latest_value is not None and previous_value is not None else None,
    }


def alpha_macro_indicators(api_key: str) -> dict[str, Any]:
    indicators: dict[str, Any] = {}
    specs = {
        "fed_effective_rate": ("FEDERAL_FUNDS_RATE", {"interval": "daily"}),
        "cpi": ("CPI", {"interval": "monthly"}),
        "inflation": ("INFLATION", {}),
        "unemployment": ("UNEMPLOYMENT", {}),
        "nonfarm_payroll": ("NONFARM_PAYROLL", {}),
        "real_gdp": ("REAL_GDP", {"interval": "quarterly"}),
        "retail_sales": ("RETAIL_SALES", {}),
        "durable_goods": ("DURABLES", {}),
    }
    for name, (function, params) in specs.items():
        try:
            indicators[name] = latest_alpha_value(api_key, function, **params)
        except Exception as exc:
            indicators[name] = {"available": False, "source": "Alpha Vantage", "function": function, "error": str(exc)}
    curve: dict[str, Any] = {}
    for maturity in ["3month", "2year", "5year", "10year", "30year"]:
        try:
            curve[maturity] = latest_alpha_value(api_key, "TREASURY_YIELD", interval="daily", maturity=maturity)
        except Exception as exc:
            curve[maturity] = {"available": False, "source": "Alpha Vantage", "function": "TREASURY_YIELD", "maturity": maturity, "error": str(exc)}
    indicators["us_treasury_curve"] = curve
    try:
        y2 = curve.get("2year", {}).get("value")
        y10 = curve.get("10year", {}).get("value")
        y3m = curve.get("3month", {}).get("value")
        y30 = curve.get("30year", {}).get("value")
        indicators["yield_curve_summary"] = {
            "available": y2 is not None and y10 is not None,
            "source": "Alpha Vantage",
            "ten_minus_two_bp": round((y10 - y2) * 100, 2) if y10 is not None and y2 is not None else None,
            "ten_minus_three_month_bp": round((y10 - y3m) * 100, 2) if y10 is not None and y3m is not None else None,
            "thirty_minus_ten_bp": round((y30 - y10) * 100, 2) if y30 is not None and y10 is not None else None,
        }
    except TypeError:
        indicators["yield_curve_summary"] = {"available": False, "source": "Alpha Vantage"}
    return indicators


def yahoo_chart_latest(symbol: str) -> dict[str, Any]:
    response = requests.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
        params={"range": "5d", "interval": "1d"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    result = ((data.get("chart") or {}).get("result") or [None])[0]
    if not result:
        return {"available": False, "source": "Yahoo Finance", "symbol": symbol, "message": data.get("chart", {}).get("error")}
    meta = result.get("meta") or {}
    quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
    closes = [value for value in quote.get("close", []) if value is not None]
    timestamps = result.get("timestamp") or []
    latest_close = closes[-1] if closes else meta.get("regularMarketPrice")
    previous_close = closes[-2] if len(closes) >= 2 else None
    latest_ts = timestamps[-1] if timestamps else meta.get("regularMarketTime")
    return {
        "available": latest_close is not None,
        "source": "Yahoo Finance",
        "symbol": symbol,
        "timestamp": datetime.fromtimestamp(latest_ts, timezone.utc).isoformat() if latest_ts else None,
        "value": round(float(latest_close), 6) if latest_close is not None else None,
        "previous_value": round(float(previous_close), 6) if previous_close is not None else None,
        "change_pct": round((float(latest_close) / float(previous_close) - 1) * 100, 4) if latest_close is not None and previous_close else None,
    }


def market_risk_indicators() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, symbol in {"vix": "^VIX", "dxy": "DX-Y.NYB"}.items():
        try:
            out[name] = yahoo_chart_latest(symbol)
        except Exception as exc:
            out[name] = {"available": False, "source": "Yahoo Finance", "symbol": symbol, "error": str(exc)}
    return out


def fetch_cot_market(label: str, market_filter: str) -> dict[str, Any]:
    params = {
        "$select": "report_date_as_yyyy_mm_dd,market_and_exchange_names,noncomm_positions_long_all,noncomm_positions_short_all,comm_positions_long_all,comm_positions_short_all",
        "$where": f"upper(market_and_exchange_names) like '%{market_filter.upper()}%'",
        "$order": "report_date_as_yyyy_mm_dd DESC",
        "$limit": "1",
    }
    response = requests.get("https://publicreporting.cftc.gov/resource/6dca-aqww.json", params=params, timeout=30)
    response.raise_for_status()
    rows = response.json()
    if not rows:
        return {"available": False, "source": "CFTC COT Legacy Futures Only", "market": label}
    row = rows[0]
    try:
        noncomm_long = float(row.get("noncomm_positions_long_all") or 0)
        noncomm_short = float(row.get("noncomm_positions_short_all") or 0)
        comm_long = float(row.get("comm_positions_long_all") or 0)
        comm_short = float(row.get("comm_positions_short_all") or 0)
    except (TypeError, ValueError):
        return {"available": False, "source": "CFTC COT Legacy Futures Only", "market": label, "raw": row}
    return {
        "available": True,
        "source": "CFTC COT Legacy Futures Only",
        "market": label,
        "report_date": row.get("report_date_as_yyyy_mm_dd"),
        "market_name": row.get("market_and_exchange_names"),
        "noncommercial_net": noncomm_long - noncomm_short,
        "noncommercial_long": noncomm_long,
        "noncommercial_short": noncomm_short,
        "commercial_net": comm_long - comm_short,
        "commercial_long": comm_long,
        "commercial_short": comm_short,
    }


def cot_snapshot() -> dict[str, Any]:
    filters = {
        "gold": "GOLD - COMMODITY",
        "silver": "SILVER - COMMODITY",
        "us_dollar_index": "U.S. DOLLAR INDEX",
        "euro_fx": "EURO FX",
        "british_pound": "BRITISH POUND",
        "japanese_yen": "JAPANESE YEN",
        "swiss_franc": "SWISS FRANC",
        "canadian_dollar": "CANADIAN DOLLAR",
        "australian_dollar": "AUSTRALIAN DOLLAR",
        "new_zealand_dollar": "NEW ZEALAND DOLLAR",
        "bitcoin": "BITCOIN",
    }
    out: dict[str, Any] = {}
    for label, market_filter in filters.items():
        try:
            out[label] = fetch_cot_market(label, market_filter)
        except Exception as exc:
            out[label] = {"available": False, "source": "CFTC COT Legacy Futures Only", "market": label, "error": str(exc)}
    return out


def coingecko_crypto_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {"source": "CoinGecko", "global": {}, "assets": {}}
    try:
        response = requests.get("https://api.coingecko.com/api/v3/global", headers={"accept": "application/json"}, timeout=30)
        response.raise_for_status()
        data = response.json().get("data") or {}
        snapshot["global"] = {
            "available": True,
            "total_market_cap_usd": (data.get("total_market_cap") or {}).get("usd"),
            "total_volume_usd": (data.get("total_volume") or {}).get("usd"),
            "btc_dominance_pct": (data.get("market_cap_percentage") or {}).get("btc"),
            "eth_dominance_pct": (data.get("market_cap_percentage") or {}).get("eth"),
            "market_cap_change_24h_pct": data.get("market_cap_change_percentage_24h_usd"),
        }
    except Exception as exc:
        snapshot["global"] = {"available": False, "error": str(exc)}
    for coin_id, symbol in {"bitcoin": "BTCUSD", "ethereum": "ETHUSD"}.items():
        try:
            response = requests.get(
                f"https://api.coingecko.com/api/v3/coins/{coin_id}",
                params={"localization": "false", "tickers": "false", "market_data": "true", "community_data": "true", "developer_data": "false", "sparkline": "false"},
                headers={"accept": "application/json"},
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
            market = data.get("market_data") or {}
            community = data.get("community_data") or {}
            snapshot["assets"][symbol] = {
                "available": True,
                "market_cap_usd": (market.get("market_cap") or {}).get("usd"),
                "volume_24h_usd": (market.get("total_volume") or {}).get("usd"),
                "price_change_24h_pct": market.get("price_change_percentage_24h"),
                "price_change_7d_pct": market.get("price_change_percentage_7d"),
                "price_change_30d_pct": market.get("price_change_percentage_30d"),
                "community_score": data.get("community_score"),
                "sentiment_votes_up_pct": community.get("sentiment_votes_up_percentage"),
            }
        except Exception as exc:
            snapshot["assets"][symbol] = {"available": False, "error": str(exc)}
    return snapshot


def unavailable_macro_slots() -> dict[str, Any]:
    return {
        "central_bank_decision_calendar": {
            "available": False,
            "reason": "No stable free machine-readable calendar is configured yet.",
            "needed_for": ["Fed", "ECB", "BOJ"],
            "config_hook": "ECONOMIC_CALENDAR_PROVIDER_URL",
        },
        "current_policy_rates_non_us": {
            "available": False,
            "reason": "USD effective fed funds is available; ECB/BOJ policy rates need ECB/BOJ/FRED/paid calendar connector.",
            "available_us_proxy": "macro.alpha_vantage.fed_effective_rate",
        },
        "options_iv_put_call": {
            "available": False,
            "reason": "Cboe/Yahoo option-chain endpoints need dedicated access or crumb/session handling; no stable provider configured.",
            "config_hook": "OPTIONS_DATA_PROVIDER_URL",
        },
        "etf_flows": {
            "available": False,
            "reason": "ETF creations/redemptions/fund-flow feeds usually require issuer, exchange, or data-vendor access.",
            "config_hook": "ETF_FLOW_PROVIDER_URL",
        },
    }


def build_macro_snapshot(symbols: list[str], state: dict[str, Any], alpha_key: str | None) -> dict[str, Any]:
    cached = state.get("macro_cache") or {}
    fetched_at = cached.get("fetched_at")
    if fetched_at:
        try:
            age = datetime.now(timezone.utc) - datetime.fromisoformat(fetched_at)
            if age.total_seconds() < MACRO_REFRESH_SECONDS and isinstance(cached.get("snapshot"), dict):
                return cached["snapshot"]
        except ValueError:
            pass

    snapshot: dict[str, Any] = {
        "enabled": True,
        "as_of": utc_now(),
        "symbols": symbols,
        "alpha_vantage": {},
        "market_risk": {},
        "cot": {},
        "crypto_market_chain_proxy": {},
        "unavailable": unavailable_macro_slots(),
    }
    if alpha_key:
        try:
            snapshot["alpha_vantage"] = alpha_macro_indicators(alpha_key)
        except Exception as exc:
            snapshot["alpha_vantage"] = {"available": False, "error": str(exc)}
    else:
        snapshot["alpha_vantage"] = {"available": False, "reason": "ALPHAVANTAGE_API_KEY is not configured"}
    try:
        snapshot["market_risk"] = market_risk_indicators()
    except Exception as exc:
        snapshot["market_risk"] = {"available": False, "error": str(exc)}
    try:
        snapshot["cot"] = cot_snapshot()
    except Exception as exc:
        snapshot["cot"] = {"available": False, "error": str(exc)}
    if any(symbol in symbols for symbol in ("BTCUSD", "ETHUSD")):
        try:
            snapshot["crypto_market_chain_proxy"] = coingecko_crypto_snapshot()
        except Exception as exc:
            snapshot["crypto_market_chain_proxy"] = {"available": False, "error": str(exc)}
    else:
        snapshot["crypto_market_chain_proxy"] = {"available": False, "reason": "No crypto symbols selected"}

    state["macro_cache"] = {"fetched_at": utc_now(), "snapshot": snapshot}
    append_jsonl(LOG_DIR / "mt5_macro_snapshots.jsonl", snapshot)
    return snapshot


def round_volume(volume: float, info: Any, *, force_min: bool = True) -> float:
    step = float(info.volume_step)
    min_volume = float(info.volume_min)
    max_volume = float(info.volume_max)
    if volume <= 0:
        return 0.0
    if not force_min and volume < min_volume:
        return 0.0
    rounded = math.floor(volume / step) * step
    if not force_min and rounded < min_volume:
        return 0.0
    rounded = max(min_volume, min(max_volume, rounded))
    return round(rounded, 8)


def target_volume_for_fraction(mt5_symbol: str, target_fraction: float, equity: float, price: float) -> float:
    info = mt5.symbol_info(mt5_symbol)
    if info is None or price <= 0:
        return 0.0
    clean = mt5_symbol.upper().removesuffix("M")
    sign = -1.0 if target_fraction < 0 else 1.0
    target_notional = abs(target_fraction) * equity
    if clean.startswith("USD") and len(clean) == 6:
        raw_volume = target_notional / float(info.trade_contract_size)
    else:
        raw_volume = target_notional / (float(info.trade_contract_size) * price)
    return sign * round_volume(raw_volume, info, force_min=False)


def current_buy_volume(mt5_symbol: str) -> float:
    return sum(position.volume for position in (mt5.positions_get(symbol=mt5_symbol) or []) if position.type == mt5.POSITION_TYPE_BUY)


def current_signed_volume(mt5_symbol: str) -> float:
    positions = mt5.positions_get(symbol=mt5_symbol) or []
    buys = sum(position.volume for position in positions if position.type == mt5.POSITION_TYPE_BUY)
    sells = sum(position.volume for position in positions if position.type == mt5.POSITION_TYPE_SELL)
    return round(buys - sells, 8)


def buy_positions_fifo(mt5_symbol: str) -> list[Any]:
    positions = [p for p in (mt5.positions_get(symbol=mt5_symbol) or []) if p.type == mt5.POSITION_TYPE_BUY]
    return sorted(positions, key=lambda position: (position.time, position.ticket))


def positions_fifo(mt5_symbol: str, position_type: int) -> list[Any]:
    positions = [p for p in (mt5.positions_get(symbol=mt5_symbol) or []) if p.type == position_type]
    return sorted(positions, key=lambda position: (position.time, position.ticket))


def deepseek_diagnostics(
    *,
    attempt: int,
    latency_ms: float | None = None,
    response: requests.Response | None = None,
    data: dict[str, Any] | None = None,
    content: str | None = None,
    error: Exception | None = None,
) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {"attempt": attempt, "latency_ms": latency_ms}
    if response is not None:
        diagnostics["status_code"] = response.status_code
        diagnostics["response_text_prefix"] = response.text[:500]
    if data is not None:
        choice = (data.get("choices") or [{}])[0]
        diagnostics["served_model"] = data.get("model")
        diagnostics["finish_reason"] = choice.get("finish_reason")
        diagnostics["usage"] = data.get("usage")
    if content is not None:
        diagnostics["content_length"] = len(content)
        diagnostics["content_prefix"] = content[:800]
        diagnostics["content_suffix"] = content[-800:] if len(content) > 800 else content
    if error is not None:
        diagnostics["error_type"] = type(error).__name__
        diagnostics["error"] = str(error)
    return diagnostics


def deepseek_decide(payload: dict[str, Any], api_key: str, model: str) -> tuple[dict[str, Any], dict[str, Any]]:
    base_messages = [
        {
            "role": "system",
            "content": (
                "You are a no-news multi-timeframe technical trading agent. Use only the provided MT5 market data. "
                "Return strict compact JSON only. You are long-only, cost-aware, and must respect risk constraints."
            ),
        },
        {
            "role": "user",
            "content": (
                "Analyze this symbol for a 1h-close decision. The 1h bar is the primary decision bar; "
                "15m bars are internal structure for that 1h bar; 4h and 1d are higher-timeframe context. "
                "Return keys: side (buy|hold|reduce|flat), target_position_fraction (0..max), confidence (0..1), "
                "thesis, evidence (array), risk_flags (array).\n"
                f"State:\n{json.dumps(payload, ensure_ascii=False)}"
            ),
        },
    ]
    last_diagnostics: dict[str, Any] = {}
    for attempt in range(1, DEEPSEEK_MAX_ATTEMPTS + 1):
        messages = list(base_messages)
        if attempt > 1:
            messages.append({
                "role": "user",
                "content": (
                    "Retry because the previous API response was unusable. "
                    "Return one valid JSON object only, with short strings and no markdown."
                ),
            })
        started = time.time()
        try:
            response = requests.post(
                "https://api.deepseek.com/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": DEEPSEEK_MAX_TOKENS,
                    "response_format": {"type": "json_object"},
                },
                timeout=DEEPSEEK_TIMEOUT_SECONDS,
            )
            latency_ms = round((time.time() - started) * 1000, 2)
        except requests.RequestException as exc:
            last_diagnostics = deepseek_diagnostics(attempt=attempt, error=exc)
            if attempt < DEEPSEEK_MAX_ATTEMPTS:
                time.sleep(min(30, 2 ** attempt))
                continue
            raise DeepSeekDecisionError("DeepSeek request failed after retries", last_diagnostics) from exc

        if response.status_code >= 400:
            last_diagnostics = deepseek_diagnostics(attempt=attempt, latency_ms=latency_ms, response=response)
            if response.status_code in (408, 409, 429) or response.status_code >= 500:
                if attempt < DEEPSEEK_MAX_ATTEMPTS:
                    time.sleep(min(30, 2 ** attempt))
                    continue
            raise DeepSeekDecisionError(f"DeepSeek HTTP {response.status_code}", last_diagnostics)

        try:
            data = response.json()
        except ValueError as exc:
            last_diagnostics = deepseek_diagnostics(attempt=attempt, latency_ms=latency_ms, response=response, error=exc)
            if attempt < DEEPSEEK_MAX_ATTEMPTS:
                time.sleep(min(30, 2 ** attempt))
                continue
            raise DeepSeekDecisionError("DeepSeek returned non-JSON HTTP body", last_diagnostics) from exc

        choice = (data.get("choices") or [{}])[0]
        content = ((choice.get("message") or {}).get("content") or "")
        try:
            parsed = parse_json_object(content)
        except (json.JSONDecodeError, ValueError) as exc:
            last_diagnostics = deepseek_diagnostics(
                attempt=attempt,
                latency_ms=latency_ms,
                response=response,
                data=data,
                content=content,
                error=exc,
            )
            if attempt < DEEPSEEK_MAX_ATTEMPTS:
                time.sleep(min(30, 2 ** attempt))
                continue
            raise DeepSeekDecisionError("DeepSeek response could not be parsed as JSON", last_diagnostics) from exc

        meta = {
            "latency_ms": latency_ms,
            "usage": data.get("usage"),
            "served_model": data.get("model"),
            "finish_reason": choice.get("finish_reason"),
            "attempts": attempt,
            "content_length": len(content),
        }
        return parsed, meta
    raise DeepSeekDecisionError("DeepSeek request exhausted without result", last_diagnostics)


def deepseek_batch_news_memory_decide(payload: dict[str, Any], api_key: str, model: str) -> tuple[dict[str, Any], dict[str, Any]]:
    symbols = payload.get("symbols") or []
    base_messages = [
        {
            "role": "system",
            "content": (
                "You are a live 1h portfolio trading agent using MT5 technical data, Alpha Vantage news, and layered memory. "
                "You may go long or short. You must be conservative with leverage, respect the provided risk constraints, "
                "avoid overreacting to low-confidence news, and return strict compact JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                "Make one portfolio decision for every symbol at the just-closed 1h bar. "
                "The 1h bar is the execution cadence; 15m bars describe internal structure; 4h and 1d provide higher-timeframe context. "
                "Use the news snapshot as auxiliary evidence, not as a standalone trading signal. "
                "Use macro_snapshot for rates, inflation/jobs/GDP, yield curve, DXY, VIX, COT positioning, crypto market/on-chain proxies, and configured unavailable data slots. "
                "Do not invent values for unavailable macro fields; mention missing data as a risk flag when relevant. "
                "Return exactly this JSON object shape: "
                "{portfolio_view:{summary,risk_mode,dominant_drivers}, "
                "decisions:[{symbol,side,target_position_fraction,confidence,thesis,evidence,risk_flags,news_note,invalidation_condition,memory_note,"
                "decision_audit:{technical_score,news_score,macro_score,cot_score,memory_score,risk_score,final_score,main_driver,conflicts,why_not_opposite,what_would_change_my_mind}}], "
                "memory_update:{portfolio_regime,watch_items,symbol_notes}}. "
                "side must be one of buy,sell,hold,reduce,flat. target_position_fraction is signed: "
                "positive long, negative short, zero flat, within the max per-symbol limit. "
                "All audit scores must be numeric from -1.0 to 1.0 where positive favors long, negative favors short, and risk_score positive means risk allows exposure while negative means risk argues against exposure. "
                "conflicts and what_would_change_my_mind must be arrays of short strings. "
                f"Include one decision for each symbol in this list and no extra symbols: {symbols}.\n"
                f"State:\n{json.dumps(payload, ensure_ascii=False)}"
            ),
        },
    ]
    last_diagnostics: dict[str, Any] = {}
    for attempt in range(1, DEEPSEEK_MAX_ATTEMPTS + 1):
        messages = list(base_messages)
        if attempt > 1:
            messages.append({
                "role": "user",
                "content": "Retry. Return one valid JSON object only, with short strings, no markdown, and all requested decisions.",
            })
        started = time.time()
        try:
            response = requests.post(
                "https://api.deepseek.com/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": DEEPSEEK_MAX_TOKENS,
                    "response_format": {"type": "json_object"},
                },
                timeout=DEEPSEEK_TIMEOUT_SECONDS,
            )
            latency_ms = round((time.time() - started) * 1000, 2)
        except requests.RequestException as exc:
            last_diagnostics = deepseek_diagnostics(attempt=attempt, error=exc)
            if attempt < DEEPSEEK_MAX_ATTEMPTS:
                time.sleep(min(30, 2 ** attempt))
                continue
            raise DeepSeekDecisionError("DeepSeek batch request failed after retries", last_diagnostics) from exc

        if response.status_code >= 400:
            last_diagnostics = deepseek_diagnostics(attempt=attempt, latency_ms=latency_ms, response=response)
            if response.status_code in (408, 409, 429) or response.status_code >= 500:
                if attempt < DEEPSEEK_MAX_ATTEMPTS:
                    time.sleep(min(30, 2 ** attempt))
                    continue
            raise DeepSeekDecisionError(f"DeepSeek HTTP {response.status_code}", last_diagnostics)

        try:
            data = response.json()
        except ValueError as exc:
            last_diagnostics = deepseek_diagnostics(attempt=attempt, latency_ms=latency_ms, response=response, error=exc)
            if attempt < DEEPSEEK_MAX_ATTEMPTS:
                time.sleep(min(30, 2 ** attempt))
                continue
            raise DeepSeekDecisionError("DeepSeek returned non-JSON HTTP body", last_diagnostics) from exc

        choice = (data.get("choices") or [{}])[0]
        content = ((choice.get("message") or {}).get("content") or "")
        try:
            parsed = parse_json_object(content)
        except (json.JSONDecodeError, ValueError) as exc:
            last_diagnostics = deepseek_diagnostics(
                attempt=attempt,
                latency_ms=latency_ms,
                response=response,
                data=data,
                content=content,
                error=exc,
            )
            if attempt < DEEPSEEK_MAX_ATTEMPTS:
                time.sleep(min(30, 2 ** attempt))
                continue
            raise DeepSeekDecisionError("DeepSeek batch response could not be parsed as JSON", last_diagnostics) from exc

        decisions = parsed.get("decisions")
        if not isinstance(decisions, list):
            last_diagnostics = deepseek_diagnostics(attempt=attempt, latency_ms=latency_ms, response=response, data=data, content=content)
            last_diagnostics["schema_error"] = "missing decisions array"
            if attempt < DEEPSEEK_MAX_ATTEMPTS:
                time.sleep(min(30, 2 ** attempt))
                continue
            raise DeepSeekDecisionError("DeepSeek batch response missing decisions array", last_diagnostics)
        returned = {str(row.get("symbol", "")).upper() for row in decisions if isinstance(row, dict)}
        missing = set(symbols) - returned
        if missing:
            last_diagnostics = deepseek_diagnostics(attempt=attempt, latency_ms=latency_ms, response=response, data=data, content=content)
            last_diagnostics["schema_error"] = f"missing symbols: {sorted(missing)}"
            if attempt < DEEPSEEK_MAX_ATTEMPTS:
                time.sleep(min(30, 2 ** attempt))
                continue
            raise DeepSeekDecisionError("DeepSeek batch response missing symbol decisions", last_diagnostics)

        meta = {
            "latency_ms": latency_ms,
            "usage": data.get("usage"),
            "served_model": data.get("model"),
            "finish_reason": choice.get("finish_reason"),
            "attempts": attempt,
            "content_length": len(content),
        }
        return parsed, meta
    raise DeepSeekDecisionError("DeepSeek batch request exhausted without result", last_diagnostics)


def parse_json_object(content: str) -> dict[str, Any]:
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start < 0 or end <= start:
            raise
        parsed = json.loads(content[start:end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("DeepSeek response JSON is not an object")
    return parsed


@dataclass
class DecisionResult:
    symbol: str
    mt5_symbol: str
    decision_timeframe: str
    decision_bar_open: str
    intent: dict[str, Any]
    approved_target_fraction: float
    current_fraction: float
    current_volume: float
    target_volume: float
    volume_delta: float
    action: str
    blocked_reason: str | None
    order_result: dict[str, Any] | None
    call_meta: dict[str, Any]


def build_payload(symbol: str, mt5_symbol: str, account: Any, state: dict[str, Any]) -> tuple[dict[str, Any], pd.Timestamp]:
    frames = {
        "15m": compute_features(closed_frame(mt5_symbol, "15m", 220)),
        "1h": compute_features(closed_frame(mt5_symbol, "1h", 180)),
        "4h": compute_features(closed_frame(mt5_symbol, "4h", 180)),
        "1d": compute_features(closed_frame(mt5_symbol, "1d", 180)),
    }
    decision_row = frames[DECISION_TIMEFRAME].iloc[-1]
    decision_open = pd.Timestamp(decision_row["timestamp"])
    decision_close = decision_open + pd.Timedelta(hours=1)
    m15_inside = frames["15m"][(frames["15m"]["timestamp"] >= decision_open) & (frames["15m"]["timestamp"] < decision_close)]
    equity = float(account.equity)
    mapped_symbols = list(SYMBOL_MAP.values())
    current_fraction = current_position_fraction(mt5_symbol, equity)
    payload = {
        "symbol": symbol,
        "mt5_symbol": mt5_symbol,
        "generated_at": utc_now(),
        "decision_timeframe": DECISION_TIMEFRAME,
        "decision_bar": compact_row(decision_row),
        "m15_inside_1h": compact_intrabar(m15_inside.tail(4)),
        "h4_context": compact_row(frames["4h"].iloc[-1]),
        "d1_context": compact_row(frames["1d"].iloc[-1]),
        "portfolio": {
            "account_currency": account.currency,
            "equity": equity,
            "balance": float(account.balance),
            "cash_fraction_estimate": max(0.0, 1.0 - total_exposure_fraction(mapped_symbols, equity)),
            "total_exposure_fraction": total_exposure_fraction(mapped_symbols, equity),
            "position_fraction": current_fraction,
            "position_age_bars": int(state.get("positions", {}).get(symbol, {}).get("age_bars", 0)),
        },
        "risk_constraints": RISK_CONFIG,
        "trade_semantics": {
            "target_position_fraction": "desired absolute long exposure after this decision",
            "buy": "increase or maintain long exposure only",
            "hold": "keep the current position unchanged",
            "reduce": "lower current long exposure",
            "flat": "exit to zero exposure",
        },
    }
    return payload, decision_open


def build_symbol_state(symbol: str, mt5_symbol: str, account: Any, state: dict[str, Any], mapped_symbols: list[str]) -> tuple[dict[str, Any], pd.Timestamp]:
    frames = {
        "15m": compute_features(closed_frame(mt5_symbol, "15m", 220)),
        "1h": compute_features(closed_frame(mt5_symbol, "1h", 220)),
        "4h": compute_features(closed_frame(mt5_symbol, "4h", 220)),
        "1d": compute_features(closed_frame(mt5_symbol, "1d", 220)),
    }
    decision_row = frames[DECISION_TIMEFRAME].iloc[-1]
    decision_open = pd.Timestamp(decision_row["timestamp"])
    decision_close = decision_open + pd.Timedelta(hours=1)
    m15_inside = frames["15m"][(frames["15m"]["timestamp"] >= decision_open) & (frames["15m"]["timestamp"] < decision_close)]
    equity = float(account.equity)
    current_fraction = current_position_fraction(mt5_symbol, equity)
    return {
        "symbol": symbol,
        "mt5_symbol": mt5_symbol,
        "decision_bar": compact_row(decision_row),
        "recent_1h": [compact_row(row) for _, row in frames["1h"].tail(12).iterrows()],
        "m15_inside_1h": compact_intrabar(m15_inside.tail(4)),
        "h4_context": {
            "latest": compact_row(frames["4h"].iloc[-1]),
            "recent": [compact_row(row) for _, row in frames["4h"].tail(8).iterrows()],
        },
        "d1_context": {
            "latest": compact_row(frames["1d"].iloc[-1]),
            "recent": [compact_row(row) for _, row in frames["1d"].tail(6).iterrows()],
        },
        "portfolio": {
            "position_fraction_signed": round(current_fraction, 6),
            "position_volume_signed": current_signed_volume(mt5_symbol),
            "position_age_bars": int(state.get("positions", {}).get(symbol, {}).get("age_bars", 0)),
            "total_abs_exposure_fraction": round(total_exposure_fraction(mapped_symbols, equity), 6),
        },
        "memory": (state.get("memory", {}).get("symbols", {}) or {}).get(symbol, {}),
    }, decision_open


def build_batch_payload(symbols: list[str], account: Any, state: dict[str, Any], news_snapshot: dict[str, Any]) -> tuple[dict[str, Any], pd.Timestamp]:
    mapped_symbols = [SYMBOL_MAP[symbol] for symbol in symbols]
    symbol_states: list[dict[str, Any]] = []
    decision_opens: list[pd.Timestamp] = []
    for symbol in symbols:
        mt5_symbol = SYMBOL_MAP[symbol]
        if not mt5.symbol_select(mt5_symbol, True):
            raise RuntimeError(f"symbol_select failed for {mt5_symbol}: {mt5.last_error()}")
        symbol_state, decision_open = build_symbol_state(symbol, mt5_symbol, account, state, mapped_symbols)
        symbol_state["news"] = news_snapshot.get("symbol_news", {}).get(symbol, {})
        symbol_states.append(symbol_state)
        decision_opens.append(decision_open)
    decision_open = max(decision_opens)
    equity = float(account.equity)
    payload = {
        "generated_at": utc_now(),
        "symbols": symbols,
        "decision_timeframe": DECISION_TIMEFRAME,
        "decision_bar_open": decision_open.isoformat(),
        "account": {
            "currency": account.currency,
            "balance": float(account.balance),
            "equity": equity,
            "margin": float(account.margin),
            "free_margin": float(account.margin_free),
            "leverage": int(account.leverage),
            "total_abs_exposure_fraction": round(total_exposure_fraction(mapped_symbols, equity), 6),
        },
        "risk_constraints": RISK_CONFIG,
        "trade_semantics": {
            "target_position_fraction": "signed desired exposure after this decision; +0.10 means 10% equity long, -0.10 means 10% equity short",
            "buy": "increase long exposure or move from short toward long",
            "sell": "increase short exposure or move from long toward short",
            "hold": "keep current signed exposure unchanged",
            "reduce": "reduce absolute exposure without flipping direction",
            "flat": "exit to zero exposure",
        },
        "news_snapshot": news_snapshot,
        "macro_snapshot": state.get("current_macro_snapshot", {}),
        "memory": state.get("memory", {}),
        "symbol_states": symbol_states,
    }
    return payload, decision_open


def normalize_intent(intent: dict[str, Any], current_fraction: float) -> tuple[str, float, float]:
    side = str(intent.get("side", "hold")).lower()
    if side not in {"buy", "sell", "hold", "reduce", "flat"}:
        side = "hold"
    raw_target = float(intent.get("target_position_fraction", current_fraction if side == "hold" else 0.0) or 0.0)
    max_position = float(RISK_CONFIG["max_position_fraction"])
    raw_target = max(-max_position, min(max_position, raw_target))
    if side == "hold":
        target = current_fraction
    elif side == "reduce":
        if current_fraction > 0:
            target = min(current_fraction, max(0.0, raw_target))
        elif current_fraction < 0:
            target = max(current_fraction, min(0.0, raw_target))
        else:
            target = 0.0
    elif side == "flat":
        target = 0.0
    elif side == "sell":
        target = min(current_fraction, raw_target)
    else:
        target = max(current_fraction, raw_target)
    confidence = max(0.0, min(1.0, float(intent.get("confidence", 0.0) or 0.0)))
    return side, target, confidence


def approve_target(payload: dict[str, Any], side: str, target: float, confidence: float, current_fraction: float, total_exposure: float) -> tuple[float, str | None]:
    max_total_exposure = RISK_CONFIG["max_total_exposure_fraction"]
    current_abs = abs(current_fraction)
    target_abs = abs(target)
    exposure_without_symbol = max(0.0, total_exposure - current_abs)
    if total_exposure > max_total_exposure and current_abs > 0:
        scaled_abs = current_abs * max_total_exposure / total_exposure
        if target_abs > scaled_abs:
            return math.copysign(scaled_abs, current_fraction), "portfolio_exposure_deleveraged"
    if target_abs > current_abs and confidence < RISK_CONFIG["min_confidence_for_entry"]:
        return current_fraction, "confidence_below_entry_minimum"
    atr_pct = payload["decision_bar"].get("atr_pct")
    if target_abs > current_abs and atr_pct is not None and float(atr_pct) > RISK_CONFIG["max_atr_pct_for_entry"]:
        return current_fraction, "atr_pct_too_high"
    delta = abs(target - current_fraction)
    if delta > 0 and delta < RISK_CONFIG["min_position_change_fraction"]:
        return current_fraction, "position_change_below_minimum"
    if target_abs > current_abs and exposure_without_symbol + target_abs > max_total_exposure:
        allowed_abs = max(0.0, max_total_exposure - exposure_without_symbol)
        return math.copysign(min(target_abs, allowed_abs), target if target != 0 else current_fraction), "portfolio_exposure_scaled"
    return target, None


def send_delta_order(mt5_symbol: str, volume_delta: float, magic: int, execute: bool) -> dict[str, Any] | None:
    if abs(volume_delta) <= 0:
        return None
    info = mt5.symbol_info(mt5_symbol)
    tick = mt5.symbol_info_tick(mt5_symbol)
    if info is None or tick is None:
        raise RuntimeError(f"Missing symbol info/tick for {mt5_symbol}")
    if abs(volume_delta) < float(info.volume_min):
        return {
            "executed": False,
            "skipped": True,
            "reason": "volume_delta_below_symbol_minimum",
            "volume_delta": volume_delta,
            "volume_min": float(info.volume_min),
        }
    if volume_delta < 0:
        return send_reduce_orders(mt5_symbol, abs(volume_delta), info, magic, execute)
    order_type = mt5.ORDER_TYPE_BUY if volume_delta > 0 else mt5.ORDER_TYPE_SELL
    price = tick.ask if volume_delta > 0 else tick.bid
    volume = abs(volume_delta)
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": mt5_symbol,
        "volume": volume,
        "type": order_type,
        "price": price,
        "deviation": 50,
        "magic": magic,
        "comment": "agent_live",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    check = mt5.order_check(request)
    result = {
        "request": request,
        "check_retcode": check.retcode if check else None,
        "check_comment": check.comment if check else None,
        "last_error": mt5.last_error(),
        "executed": False,
    }
    if not check or check.retcode not in (0, mt5.TRADE_RETCODE_DONE):
        return result
    if execute:
        sent = mt5.order_send(request)
        result.update({
            "send_retcode": sent.retcode if sent else None,
            "send_comment": sent.comment if sent else None,
            "order": sent.order if sent else None,
            "deal": sent.deal if sent else None,
            "price": sent.price if sent else None,
            "volume": sent.volume if sent else None,
            "executed": bool(sent and sent.retcode == mt5.TRADE_RETCODE_DONE),
            "last_error_after_send": mt5.last_error(),
        })
    return result


def send_reduce_orders(mt5_symbol: str, target_reduce_volume: float, info: Any, magic: int, execute: bool) -> dict[str, Any]:
    positions = buy_positions_fifo(mt5_symbol)
    if not positions:
        return {"executed": False, "skipped": True, "reason": "no_long_position_to_reduce"}
    remaining = min(target_reduce_volume, sum(position.volume for position in positions))
    fills: list[dict[str, Any]] = []
    total_requested = 0.0
    total_executed = 0.0
    for position in positions:
        if remaining < float(info.volume_min):
            break
        close_volume = min(float(position.volume), remaining)
        close_volume = round_volume(close_volume, info)
        if close_volume < float(info.volume_min):
            break
        tick = mt5.symbol_info_tick(mt5_symbol)
        if tick is None:
            fills.append({"ticket": position.ticket, "executed": False, "reason": "missing_tick", "last_error": mt5.last_error()})
            break
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": mt5_symbol,
            "volume": close_volume,
            "type": mt5.ORDER_TYPE_SELL,
            "position": position.ticket,
            "price": tick.bid,
            "deviation": 50,
            "magic": magic,
            "comment": "agent_live",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        check = mt5.order_check(request)
        fill = {
            "ticket": position.ticket,
            "request": request,
            "check_retcode": check.retcode if check else None,
            "check_comment": check.comment if check else None,
            "last_error": mt5.last_error(),
            "executed": False,
        }
        total_requested += close_volume
        if check and check.retcode in (0, mt5.TRADE_RETCODE_DONE):
            if execute:
                sent = mt5.order_send(request)
                fill.update({
                    "send_retcode": sent.retcode if sent else None,
                    "send_comment": sent.comment if sent else None,
                    "order": sent.order if sent else None,
                    "deal": sent.deal if sent else None,
                    "price": sent.price if sent else None,
                    "volume": sent.volume if sent else None,
                    "executed": bool(sent and sent.retcode == mt5.TRADE_RETCODE_DONE),
                    "last_error_after_send": mt5.last_error(),
                })
                if sent and sent.retcode == mt5.TRADE_RETCODE_DONE:
                    total_executed += float(sent.volume)
                    remaining = round(max(0.0, remaining - float(sent.volume)), 8)
            else:
                fill["dry_checked"] = True
                remaining = round(max(0.0, remaining - close_volume), 8)
        fills.append(fill)
        if fills[-1].get("check_retcode") not in (0, mt5.TRADE_RETCODE_DONE):
            break
    return {
        "executed": total_executed > 0 if execute else False,
        "reduce_target_volume": target_reduce_volume,
        "reduce_requested_volume": round(total_requested, 8),
        "reduce_executed_volume": round(total_executed, 8),
        "remaining_unreduced_volume": round(remaining, 8),
        "fills": fills,
    }


def close_positions_for_side(mt5_symbol: str, position_type: int, target_close_volume: float, magic: int, execute: bool) -> dict[str, Any]:
    info = mt5.symbol_info(mt5_symbol)
    if info is None:
        return {"executed": False, "skipped": True, "reason": "missing_symbol_info"}
    positions = positions_fifo(mt5_symbol, position_type)
    if not positions:
        return {"executed": False, "skipped": True, "reason": "no_positions_to_close"}
    remaining = min(target_close_volume, sum(position.volume for position in positions))
    fills: list[dict[str, Any]] = []
    total_requested = 0.0
    total_executed = 0.0
    for position in positions:
        if remaining < float(info.volume_min):
            break
        close_volume = round_volume(min(float(position.volume), remaining), info)
        if close_volume < float(info.volume_min):
            break
        tick = mt5.symbol_info_tick(mt5_symbol)
        if tick is None:
            fills.append({"ticket": position.ticket, "executed": False, "reason": "missing_tick", "last_error": mt5.last_error()})
            break
        order_type = mt5.ORDER_TYPE_SELL if position_type == mt5.POSITION_TYPE_BUY else mt5.ORDER_TYPE_BUY
        price = tick.bid if order_type == mt5.ORDER_TYPE_SELL else tick.ask
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": mt5_symbol,
            "volume": close_volume,
            "type": order_type,
            "position": position.ticket,
            "price": price,
            "deviation": 50,
            "magic": magic,
            "comment": "agent_news_memory",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        check = mt5.order_check(request)
        fill = {
            "ticket": position.ticket,
            "request": request,
            "check_retcode": check.retcode if check else None,
            "check_comment": check.comment if check else None,
            "last_error": mt5.last_error(),
            "executed": False,
        }
        total_requested += close_volume
        if check and check.retcode in (0, mt5.TRADE_RETCODE_DONE):
            if execute:
                sent = mt5.order_send(request)
                fill.update({
                    "send_retcode": sent.retcode if sent else None,
                    "send_comment": sent.comment if sent else None,
                    "order": sent.order if sent else None,
                    "deal": sent.deal if sent else None,
                    "price": sent.price if sent else None,
                    "volume": sent.volume if sent else None,
                    "executed": bool(sent and sent.retcode == mt5.TRADE_RETCODE_DONE),
                    "last_error_after_send": mt5.last_error(),
                })
                if sent and sent.retcode == mt5.TRADE_RETCODE_DONE:
                    total_executed += float(sent.volume)
                    remaining = round(max(0.0, remaining - float(sent.volume)), 8)
            else:
                fill["dry_checked"] = True
                remaining = round(max(0.0, remaining - close_volume), 8)
        fills.append(fill)
        if fills[-1].get("check_retcode") not in (0, mt5.TRADE_RETCODE_DONE):
            break
    return {
        "executed": total_executed > 0 if execute else False,
        "close_requested_volume": round(total_requested, 8),
        "close_executed_volume": round(total_executed, 8),
        "remaining_unclosed_volume": round(remaining, 8),
        "fills": fills,
    }


def open_signed_order(mt5_symbol: str, signed_volume: float, magic: int, execute: bool) -> dict[str, Any] | None:
    if abs(signed_volume) <= 0:
        return None
    info = mt5.symbol_info(mt5_symbol)
    tick = mt5.symbol_info_tick(mt5_symbol)
    if info is None or tick is None:
        raise RuntimeError(f"Missing symbol info/tick for {mt5_symbol}")
    volume = round_volume(abs(signed_volume), info, force_min=False)
    if volume < float(info.volume_min):
        return {
            "executed": False,
            "skipped": True,
            "reason": "volume_below_symbol_minimum",
            "signed_volume": signed_volume,
            "volume_min": float(info.volume_min),
        }
    order_type = mt5.ORDER_TYPE_BUY if signed_volume > 0 else mt5.ORDER_TYPE_SELL
    price = tick.ask if signed_volume > 0 else tick.bid
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": mt5_symbol,
        "volume": volume,
        "type": order_type,
        "price": price,
        "deviation": 50,
        "magic": magic,
        "comment": "agent_news_memory",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    check = mt5.order_check(request)
    result = {
        "request": request,
        "check_retcode": check.retcode if check else None,
        "check_comment": check.comment if check else None,
        "last_error": mt5.last_error(),
        "executed": False,
    }
    if not check or check.retcode not in (0, mt5.TRADE_RETCODE_DONE):
        return result
    if execute:
        sent = mt5.order_send(request)
        result.update({
            "send_retcode": sent.retcode if sent else None,
            "send_comment": sent.comment if sent else None,
            "order": sent.order if sent else None,
            "deal": sent.deal if sent else None,
            "price": sent.price if sent else None,
            "volume": sent.volume if sent else None,
            "executed": bool(sent and sent.retcode == mt5.TRADE_RETCODE_DONE),
            "last_error_after_send": mt5.last_error(),
        })
    return result


def send_signed_target_order(mt5_symbol: str, current_volume: float, target_volume: float, magic: int, execute: bool) -> dict[str, Any] | None:
    delta = round(target_volume - current_volume, 8)
    if abs(delta) <= 0:
        return None
    info = mt5.symbol_info(mt5_symbol)
    if info is None:
        raise RuntimeError(f"Missing symbol info for {mt5_symbol}")
    if abs(delta) < float(info.volume_min):
        return {
            "executed": False,
            "skipped": True,
            "reason": "volume_delta_below_symbol_minimum",
            "volume_delta": delta,
            "volume_min": float(info.volume_min),
        }
    steps: list[dict[str, Any]] = []
    remaining_delta = delta
    if remaining_delta > 0:
        short_volume = sum(position.volume for position in positions_fifo(mt5_symbol, mt5.POSITION_TYPE_SELL))
        close_volume = min(short_volume, remaining_delta)
        if close_volume >= float(info.volume_min):
            close_result = close_positions_for_side(mt5_symbol, mt5.POSITION_TYPE_SELL, close_volume, magic, execute)
            steps.append({"type": "close_short", "result": close_result})
            remaining_delta = round(remaining_delta - close_volume, 8)
        if remaining_delta >= float(info.volume_min):
            steps.append({"type": "open_buy", "result": open_signed_order(mt5_symbol, remaining_delta, magic, execute)})
    else:
        need_sell = abs(remaining_delta)
        long_volume = sum(position.volume for position in positions_fifo(mt5_symbol, mt5.POSITION_TYPE_BUY))
        close_volume = min(long_volume, need_sell)
        if close_volume >= float(info.volume_min):
            close_result = close_positions_for_side(mt5_symbol, mt5.POSITION_TYPE_BUY, close_volume, magic, execute)
            steps.append({"type": "close_long", "result": close_result})
            need_sell = round(need_sell - close_volume, 8)
        if need_sell >= float(info.volume_min):
            steps.append({"type": "open_sell", "result": open_signed_order(mt5_symbol, -need_sell, magic, execute)})
    return {"executed": any(step.get("result", {}).get("executed") for step in steps), "delta": delta, "steps": steps}


def processed_symbols_key() -> str:
    return f"processed_{DECISION_TIMEFRAME}_symbols"


def processed_batch_key() -> str:
    return f"processed_{DECISION_TIMEFRAME}_batch"


def batch_done(state: dict[str, Any], bar_open: str) -> bool:
    return (state.get(processed_batch_key(), {}).get(bar_open) or {}).get("status") == "completed"


def mark_batch_done(state: dict[str, Any], bar_open: str, status: str) -> None:
    processed = state.setdefault(processed_batch_key(), {})
    processed[bar_open] = {"status": status, "updated_at": utc_now()}


def mark_symbol_done(state: dict[str, Any], bar_open: str, symbol: str, status: str) -> None:
    processed = state.setdefault(processed_symbols_key(), {})
    bar = processed.setdefault(bar_open, {})
    bar[symbol] = {"status": status, "updated_at": utc_now()}


def symbol_done(state: dict[str, Any], bar_open: str, symbol: str) -> bool:
    return symbol in state.get(processed_symbols_key(), {}).get(bar_open, {})


def update_memory(state: dict[str, Any], response: dict[str, Any], results: list[DecisionResult]) -> None:
    memory = state.setdefault("memory", {})
    memory["updated_at"] = utc_now()
    if isinstance(response.get("memory_update"), dict):
        memory["portfolio"] = response["memory_update"]
    symbol_memory = memory.setdefault("symbols", {})
    for result in results:
        note = result.intent.get("memory_note") if isinstance(result.intent, dict) else None
        symbol_memory[result.symbol] = {
            "last_decision_time": result.decision_bar_open,
            "last_action": result.action,
            "last_target_fraction": result.approved_target_fraction,
            "last_confidence": result.intent.get("confidence") if isinstance(result.intent, dict) else None,
            "last_thesis": result.intent.get("thesis") if isinstance(result.intent, dict) else None,
            "note": note,
        }


def decisions_by_symbol(response: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = response.get("decisions") or []
    if not isinstance(rows, list):
        return {}
    return {str(row.get("symbol", "")).upper(): row for row in rows if isinstance(row, dict)}


def clamp_score(value: Any) -> float | None:
    try:
        return round(max(-1.0, min(1.0, float(value))), 4)
    except (TypeError, ValueError):
        return None


def normalize_decision_audit(intent: dict[str, Any]) -> dict[str, Any]:
    audit = intent.get("decision_audit")
    if not isinstance(audit, dict):
        return {
            "available": False,
            "technical_score": None,
            "news_score": None,
            "macro_score": None,
            "cot_score": None,
            "memory_score": None,
            "risk_score": None,
            "final_score": None,
            "main_driver": None,
            "conflicts": [],
            "why_not_opposite": None,
            "what_would_change_my_mind": [],
        }
    normalized = {"available": True}
    for key in ["technical_score", "news_score", "macro_score", "cot_score", "memory_score", "risk_score", "final_score"]:
        normalized[key] = clamp_score(audit.get(key))
    normalized["main_driver"] = str(audit.get("main_driver") or "")[:80] or None
    conflicts = audit.get("conflicts")
    if isinstance(conflicts, str):
        conflicts = [conflicts]
    normalized["conflicts"] = [str(item)[:240] for item in (conflicts or [])[:6] if item is not None]
    normalized["why_not_opposite"] = str(audit.get("why_not_opposite") or "")[:500] or None
    changes = audit.get("what_would_change_my_mind")
    if isinstance(changes, str):
        changes = [changes]
    normalized["what_would_change_my_mind"] = [str(item)[:240] for item in (changes or [])[:6] if item is not None]
    return normalized


def run_once(args: argparse.Namespace, state: dict[str, Any], state_path: Path) -> list[DecisionResult]:
    if not mt5.initialize(path=args.terminal_path, login=args.login, password=args.password, server=args.server, timeout=60000):
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
    try:
        account = mt5.account_info()
        if account is None:
            raise RuntimeError(f"MT5 account_info failed: {mt5.last_error()}")
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is not configured")
        alpha_key = os.environ.get("ALPHAVANTAGE_API_KEY")
        results: list[DecisionResult] = []
        selected_symbols = [symbol.strip().upper() for symbol in args.symbols.split(",") if symbol.strip()]
        unknown = sorted(set(selected_symbols) - set(SYMBOL_MAP))
        if unknown:
            raise RuntimeError(f"Unknown symbols: {unknown}")

        news_snapshot = build_news_snapshot(selected_symbols, state, alpha_key)
        macro_snapshot = build_macro_snapshot(selected_symbols, state, alpha_key)
        state["current_macro_snapshot"] = macro_snapshot
        payload, decision_open_ts = build_batch_payload(selected_symbols, account, state, news_snapshot)
        decision_open = decision_open_ts.isoformat()
        if args.skip_seen and batch_done(state, decision_open):
            return []

        try:
            response, call_meta = deepseek_batch_news_memory_decide(payload, api_key, args.model)
            intent_map = decisions_by_symbol(response)
            mapped_symbols = [SYMBOL_MAP[symbol] for symbol in selected_symbols]
            total_exposure = total_exposure_fraction(mapped_symbols, float(account.equity))
            state_by_symbol = {row["symbol"]: row for row in payload["symbol_states"]}
            for symbol in selected_symbols:
                mt5_symbol = SYMBOL_MAP[symbol]
                symbol_state = state_by_symbol[symbol]
                current_fraction = float(symbol_state["portfolio"]["position_fraction_signed"])
                current_volume = current_signed_volume(mt5_symbol)
                intent = intent_map.get(symbol, {"symbol": symbol, "side": "hold", "target_position_fraction": current_fraction, "confidence": 0.0})
                side, target, confidence = normalize_intent(intent, current_fraction)
                approved_target, blocked_reason = approve_target(symbol_state, side, target, confidence, current_fraction, total_exposure)
                tick = mt5.symbol_info_tick(mt5_symbol)
                if tick is None:
                    raise RuntimeError(f"Missing tick for {mt5_symbol}")
                price = float(tick.ask if approved_target >= current_fraction else tick.bid)
                target_volume = target_volume_for_fraction(mt5_symbol, approved_target, float(account.equity), price)
                volume_delta = round(target_volume - current_volume, 8)
                if blocked_reason:
                    volume_delta = 0.0
                    target_volume = current_volume
                audit = normalize_decision_audit(intent)
                action = "hold"
                if volume_delta > 0:
                    action = "buy_or_cover"
                elif volume_delta < 0:
                    action = "sell_or_short"
                order_result = send_signed_target_order(mt5_symbol, current_volume, target_volume, args.magic, args.execute) if action != "hold" else None
                result = DecisionResult(
                    symbol=symbol,
                    mt5_symbol=mt5_symbol,
                    decision_timeframe=DECISION_TIMEFRAME,
                    decision_bar_open=decision_open,
                    intent=intent,
                    approved_target_fraction=approved_target,
                    current_fraction=current_fraction,
                    current_volume=current_volume,
                    target_volume=target_volume,
                    volume_delta=volume_delta,
                    action=action,
                    blocked_reason=blocked_reason,
                    order_result=order_result,
                    call_meta=call_meta,
                )
                append_jsonl(LOG_DIR / "mt5_news_memory_decisions.jsonl", result.__dict__)
                append_jsonl(LOG_DIR / "mt5_news_memory_audit.jsonl", {
                    "ts": utc_now(),
                    "symbol": symbol,
                    "mt5_symbol": mt5_symbol,
                    "decision_timeframe": DECISION_TIMEFRAME,
                    "decision_bar_open": decision_open,
                    "side": side,
                    "approved_target_fraction": approved_target,
                    "current_fraction": current_fraction,
                    "confidence": confidence,
                    "blocked_reason": blocked_reason,
                    "action": action,
                    "news_note": intent.get("news_note"),
                    "thesis": intent.get("thesis"),
                    "audit": audit,
                    "call_meta": call_meta,
                })
                results.append(result)
            append_jsonl(LOG_DIR / "mt5_news_memory_batch_responses.jsonl", {
                "ts": utc_now(),
                "decision_bar_open": decision_open,
                "response": response,
                "call_meta": call_meta,
            })
            update_memory(state, response, results)
            mark_batch_done(state, decision_open, "completed")
        except Exception as exc:
            error_row = {
                "ts": utc_now(),
                "decision_timeframe": DECISION_TIMEFRAME,
                "decision_bar_open": decision_open,
                "error": str(exc),
            }
            if isinstance(exc, DeepSeekDecisionError):
                error_row["diagnostics"] = exc.diagnostics
            append_jsonl(LOG_DIR / "mt5_news_memory_errors.jsonl", error_row)
            mark_batch_done(state, decision_open, "failed")
            if args.once:
                raise

        state[f"last_processed_{DECISION_TIMEFRAME}_open"] = decision_open
        state["updated_at"] = utc_now()
        save_state(state_path, state)
        if results:
            state["updated_at"] = utc_now()
        return results
    finally:
        mt5.shutdown()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--terminal-path", default=os.environ.get("MT5_TERMINAL_PATH", r"C:\Program Files\MetaTrader 5\terminal64.exe"))
    parser.add_argument("--login", type=int, default=int(os.environ.get("MT5_LOGIN", "0")))
    parser.add_argument("--password", default=os.environ.get("MT5_PASSWORD", ""))
    parser.add_argument("--server", default=os.environ.get("MT5_SERVER", "Exness-MT5Trial5"))
    parser.add_argument("--symbols", default="AUDUSD,BTCUSD,ETHUSD,EURUSD,GBPUSD,NZDUSD,USDCAD,USDCHF,USDJPY,XAGUSD,XAUUSD")
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-pro"))
    parser.add_argument("--magic", type=int, default=26051801)
    parser.add_argument("--interval-seconds", type=int, default=300)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--skip-seen", action="store_true")
    return parser.parse_args()


def main() -> None:
    load_dotenv(RUNTIME_DIR / ".env")
    args = parse_args()
    if not args.login:
        raise RuntimeError("MT5 login is not configured")
    if not args.password:
        raise RuntimeError("MT5 password is not configured")
    if not os.environ.get("ALPHAVANTAGE_API_KEY"):
        raise RuntimeError("ALPHAVANTAGE_API_KEY is not configured")
    state_path = RUNTIME_DIR / "mt5_news_memory_state.json"
    state = load_state(state_path)
    while True:
        started = utc_now()
        try:
            results = run_once(args, state, state_path)
            append_jsonl(LOG_DIR / "mt5_news_memory_runs.jsonl", {
                "ts": started,
                "mode": "execute" if args.execute else "shadow",
                "runner": "news_memory_1h_batch",
                "result_count": len(results),
                "results": [result.__dict__ for result in results],
            })
            save_state(state_path, state)
        except Exception as exc:
            append_jsonl(LOG_DIR / "mt5_news_memory_errors.jsonl", {"ts": utc_now(), "error": str(exc)})
            if args.once:
                raise
        if args.once:
            return
        time.sleep(max(30, args.interval_seconds))


if __name__ == "__main__":
    main()
