from __future__ import annotations

import argparse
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
}


RISK_CONFIG = {
    "max_position_fraction": 0.20,
    "max_total_exposure_fraction": 1.00,
    "min_confidence_for_entry": 0.70,
    "max_atr_pct_for_entry": 0.08,
    "allow_short": False,
    "min_position_change_fraction": 0.05,
}

DEEPSEEK_MAX_ATTEMPTS = 3
DEEPSEEK_MAX_TOKENS = 6000
DEEPSEEK_TIMEOUT_SECONDS = 300
DECISION_TIMEFRAME = "1h"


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
    return max(0.0, total / equity) if equity > 0 else 0.0


def total_exposure_fraction(symbols: list[str], equity: float) -> float:
    return sum(current_position_fraction(symbol, equity) for symbol in symbols)


def load_state(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {f"last_processed_{DECISION_TIMEFRAME}_open": None, "positions": {}, "cooldowns": {}}


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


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
    target_notional = max(0.0, target_fraction) * equity
    if clean.startswith("USD") and len(clean) == 6:
        raw_volume = target_notional / float(info.trade_contract_size)
    else:
        raw_volume = target_notional / (float(info.trade_contract_size) * price)
    return round_volume(raw_volume, info, force_min=False)


def current_buy_volume(mt5_symbol: str) -> float:
    return sum(position.volume for position in (mt5.positions_get(symbol=mt5_symbol) or []) if position.type == mt5.POSITION_TYPE_BUY)


def buy_positions_fifo(mt5_symbol: str) -> list[Any]:
    positions = [p for p in (mt5.positions_get(symbol=mt5_symbol) or []) if p.type == mt5.POSITION_TYPE_BUY]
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


def normalize_intent(intent: dict[str, Any], current_fraction: float) -> tuple[str, float, float]:
    side = str(intent.get("side", "hold")).lower()
    if side not in {"buy", "hold", "reduce", "flat"}:
        side = "hold"
    raw_target = float(intent.get("target_position_fraction", current_fraction if side == "hold" else 0.0) or 0.0)
    raw_target = max(0.0, min(RISK_CONFIG["max_position_fraction"], raw_target))
    if side == "hold":
        target = current_fraction
    elif side == "reduce":
        target = min(current_fraction, raw_target)
    elif side == "flat":
        target = 0.0
    else:
        target = max(current_fraction, raw_target)
    confidence = max(0.0, min(1.0, float(intent.get("confidence", 0.0) or 0.0)))
    return side, target, confidence


def approve_target(payload: dict[str, Any], side: str, target: float, confidence: float, current_fraction: float, total_exposure: float) -> tuple[float, str | None]:
    max_total_exposure = RISK_CONFIG["max_total_exposure_fraction"]
    if total_exposure > max_total_exposure and current_fraction > 0:
        scaled_target = current_fraction * max_total_exposure / total_exposure
        if target > scaled_target:
            return max(0.0, scaled_target), "portfolio_exposure_deleveraged"
    if target > current_fraction and confidence < RISK_CONFIG["min_confidence_for_entry"]:
        return current_fraction, "confidence_below_entry_minimum"
    atr_pct = payload["decision_bar"].get("atr_pct")
    if target > current_fraction and atr_pct is not None and float(atr_pct) > RISK_CONFIG["max_atr_pct_for_entry"]:
        return current_fraction, "atr_pct_too_high"
    delta = abs(target - current_fraction)
    if delta > 0 and delta < RISK_CONFIG["min_position_change_fraction"]:
        return current_fraction, "position_change_below_minimum"
    added = max(0.0, target - current_fraction)
    if added > 0 and total_exposure + added > max_total_exposure:
        target = max(current_fraction, max_total_exposure - (total_exposure - current_fraction))
        return target, "portfolio_exposure_scaled"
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


def processed_symbols_key() -> str:
    return f"processed_{DECISION_TIMEFRAME}_symbols"


def mark_symbol_done(state: dict[str, Any], bar_open: str, symbol: str, status: str) -> None:
    processed = state.setdefault(processed_symbols_key(), {})
    bar = processed.setdefault(bar_open, {})
    bar[symbol] = {"status": status, "updated_at": utc_now()}


def symbol_done(state: dict[str, Any], bar_open: str, symbol: str) -> bool:
    return symbol in state.get(processed_symbols_key(), {}).get(bar_open, {})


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
        results: list[DecisionResult] = []
        selected_symbols = [symbol.strip().upper() for symbol in args.symbols.split(",") if symbol.strip()]
        for symbol in selected_symbols:
            mt5_symbol = SYMBOL_MAP[symbol]
            if not mt5.symbol_select(mt5_symbol, True):
                raise RuntimeError(f"symbol_select failed for {mt5_symbol}: {mt5.last_error()}")
            payload, decision_open_ts = build_payload(symbol, mt5_symbol, account, state)
            decision_open = decision_open_ts.isoformat()
            if args.skip_seen and symbol_done(state, decision_open, symbol):
                continue
            try:
                current_fraction = float(payload["portfolio"]["position_fraction"])
                total_exposure = float(payload["portfolio"]["total_exposure_fraction"])
                intent, call_meta = deepseek_decide(payload, api_key, args.model)
                side, target, confidence = normalize_intent(intent, current_fraction)
                approved_target, blocked_reason = approve_target(payload, side, target, confidence, current_fraction, total_exposure)
                tick = mt5.symbol_info_tick(mt5_symbol)
                price = float(tick.ask if approved_target >= current_fraction else tick.bid)
                target_volume = target_volume_for_fraction(mt5_symbol, approved_target, float(account.equity), price)
                current_volume = current_buy_volume(mt5_symbol)
                volume_delta = round(target_volume - current_volume, 8)
                if blocked_reason:
                    volume_delta = 0.0
                action = "hold"
                if volume_delta > 0:
                    action = "buy"
                elif volume_delta < 0:
                    action = "sell_reduce"
                order_result = send_delta_order(mt5_symbol, volume_delta, args.magic, args.execute) if action != "hold" else None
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
                append_jsonl(LOG_DIR / "mt5_live_decisions.jsonl", result.__dict__)
                results.append(result)
                mark_symbol_done(state, decision_open, symbol, "completed")
            except Exception as exc:
                error_row = {
                    "ts": utc_now(),
                    "symbol": symbol,
                    "decision_timeframe": DECISION_TIMEFRAME,
                    "decision_bar_open": decision_open,
                    "error": str(exc),
                }
                if isinstance(exc, DeepSeekDecisionError):
                    error_row["diagnostics"] = exc.diagnostics
                append_jsonl(LOG_DIR / "mt5_live_errors.jsonl", error_row)
                mark_symbol_done(state, decision_open, symbol, "failed")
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
    parser.add_argument("--login", type=int, default=int(os.environ["MT5_LOGIN"]) if os.environ.get("MT5_LOGIN") else None)
    parser.add_argument("--password", default=os.environ.get("MT5_PASSWORD", ""))
    parser.add_argument("--server", default=os.environ.get("MT5_SERVER", ""))
    parser.add_argument("--symbols", default="BTCUSD,ETHUSD,XAGUSD,XAUUSD")
    parser.add_argument("--model", default="deepseek-v4-pro")
    parser.add_argument("--magic", type=int, default=26050601)
    parser.add_argument("--interval-seconds", type=int, default=300)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--skip-seen", action="store_true")
    return parser.parse_args()


def main() -> None:
    load_dotenv(RUNTIME_DIR / ".env")
    args = parse_args()
    if args.login is None:
        raise RuntimeError("MT5_LOGIN is not configured")
    if not args.password:
        raise RuntimeError("MT5_PASSWORD is not configured")
    if not args.server:
        raise RuntimeError("MT5_SERVER is not configured")
    state_path = RUNTIME_DIR / "mt5_live_state.json"
    state = load_state(state_path)
    while True:
        started = utc_now()
        try:
            results = run_once(args, state, state_path)
            append_jsonl(LOG_DIR / "mt5_live_runs.jsonl", {
                "ts": started,
                "mode": "execute" if args.execute else "shadow",
                "result_count": len(results),
                "results": [result.__dict__ for result in results],
            })
            save_state(state_path, state)
        except Exception as exc:
            append_jsonl(LOG_DIR / "mt5_live_errors.jsonl", {"ts": utc_now(), "error": str(exc)})
            if args.once:
                raise
        if args.once:
            return
        time.sleep(max(30, args.interval_seconds))


if __name__ == "__main__":
    main()
