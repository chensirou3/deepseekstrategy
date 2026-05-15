from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from agent_trading_lab.common.config import resolve_project_path
from agent_trading_lab.common.market_schema import normalize_symbol
from agent_trading_lab.data.clean_market import processed_bars_path


def feature_path(config: dict, symbol: str, timeframe: str) -> Path:
    base = resolve_project_path(config["outputs"]["features_dir"])
    return base / f"timeframe={timeframe}" / f"symbol={symbol}" / "technical.parquet"


def _rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    return pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)


def _atr(df: pd.DataFrame, window: int) -> pd.Series:
    return _true_range(df).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()


def _adx(df: pd.DataFrame, window: int) -> pd.DataFrame:
    high = df["high"]
    low = df["low"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)
    atr = _atr(df, window)
    plus_di = 100 * plus_dm.ewm(alpha=1 / window, adjust=False, min_periods=window).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / window, adjust=False, min_periods=window).mean() / atr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    return pd.DataFrame({"plus_di": plus_di, "minus_di": minus_di, "adx": adx})


def _kama(close: pd.Series, er_window: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    change = (close - close.shift(er_window)).abs()
    volatility = close.diff().abs().rolling(er_window, min_periods=er_window).sum()
    er = change / volatility.replace(0, np.nan)
    fast_sc = 2 / (fast + 1)
    slow_sc = 2 / (slow + 1)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
    values = np.full(len(close), np.nan, dtype=float)
    close_values = close.to_numpy(dtype=float)
    sc_values = sc.to_numpy(dtype=float)
    first_valid = np.where(~np.isnan(sc_values))[0]
    if len(first_valid) == 0:
        return pd.Series(values, index=close.index)
    start = int(first_valid[0])
    values[start] = close_values[start]
    for i in range(start + 1, len(close_values)):
        if np.isnan(sc_values[i]):
            values[i] = values[i - 1]
        else:
            values[i] = values[i - 1] + sc_values[i] * (close_values[i] - values[i - 1])
    return pd.Series(values, index=close.index)


def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window=window, min_periods=window).mean()
    std = series.rolling(window=window, min_periods=window).std()
    return (series - mean) / std.replace(0, np.nan)


def _volatility_regime(volatility: pd.Series, window: int = 500) -> pd.Series:
    low = volatility.rolling(window=window, min_periods=min(100, window)).quantile(0.33)
    high = volatility.rolling(window=window, min_periods=min(100, window)).quantile(0.66)
    return pd.Series(np.select([volatility <= low, volatility >= high], ["low", "high"], default="normal"), index=volatility.index)


def compute_technical_features(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    df = df.sort_values("timestamp").reset_index(drop=True).copy()
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ema_fast = close.ewm(span=int(params["ema_fast"]), adjust=False, min_periods=int(params["ema_fast"])).mean()
    ema_slow = close.ewm(span=int(params["ema_slow"]), adjust=False, min_periods=int(params["ema_slow"])).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=int(params["macd_signal"]), adjust=False, min_periods=int(params["macd_signal"])).mean()
    ladder_fast_len = int(params.get("ladder_fast", 25))
    ladder_slow_len = int(params.get("ladder_slow", 90))
    ladder_fast_upper = high.ewm(span=ladder_fast_len, adjust=False, min_periods=ladder_fast_len).mean()
    ladder_fast_lower = low.ewm(span=ladder_fast_len, adjust=False, min_periods=ladder_fast_len).mean()
    ladder_slow_upper = high.ewm(span=ladder_slow_len, adjust=False, min_periods=ladder_slow_len).mean()
    ladder_slow_lower = low.ewm(span=ladder_slow_len, adjust=False, min_periods=ladder_slow_len).mean()
    ema_100 = close.ewm(span=100, adjust=False, min_periods=100).mean()
    ema_200 = close.ewm(span=200, adjust=False, min_periods=200).mean()

    sma_fast = close.rolling(window=int(params["ema_fast"]), min_periods=int(params["ema_fast"])).mean()
    sma_slow = close.rolling(window=int(params["ema_slow"]), min_periods=int(params["ema_slow"])).mean()

    bb_window = int(params["bb_window"])
    bb_mid = close.rolling(window=bb_window, min_periods=bb_window).mean()
    bb_std = close.rolling(window=bb_window, min_periods=bb_window).std()
    bb_k = float(params["bb_std"])
    bb_upper = bb_mid + bb_k * bb_std
    bb_lower = bb_mid - bb_k * bb_std

    vol_window = int(params["volatility_window"])
    volume_window = int(params["volume_zscore_window"])
    breakout_window = int(params["breakout_window"])
    atr_window = int(params["atr_window"])

    base_columns = ["timestamp", "symbol", "timeframe", "open", "high", "low", "close", "volume"]
    base_columns.extend([c for c in ["spread", "spread_mean", "hour", "session", "gap_from_previous_seconds", "is_gap_from_previous", "tradable_after_gap"] if c in df.columns])
    out = df[base_columns].copy()

    out["return_1"] = close.pct_change(1)
    out["return_3"] = close.pct_change(3)
    out["return_6"] = close.pct_change(6)
    out["return_12"] = close.pct_change(12)
    out["log_return_1"] = np.log(close / close.shift(1))
    out["return_zscore"] = _rolling_zscore(out["return_1"], vol_window)

    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["ema_fast_slope_6"] = ema_fast.pct_change(6)
    out["ema_slow_slope_6"] = ema_slow.pct_change(6)

    out["ladder_fast_upper"] = ladder_fast_upper
    out["ladder_fast_lower"] = ladder_fast_lower
    out["ladder_slow_upper"] = ladder_slow_upper
    out["ladder_slow_lower"] = ladder_slow_lower
    out["ladder_ema100"] = ema_100
    out["ladder_ema200"] = ema_200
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
    out["ladder_distance_to_ema100_pct"] = close / ema_100.replace(0, np.nan) - 1
    out["ladder_distance_to_ema200_pct"] = close / ema_200.replace(0, np.nan) - 1
    out["ladder_uptrend"] = (close > ladder_fast_upper) & (close > ladder_slow_upper)
    out["ladder_downtrend"] = (close < ladder_fast_lower) & (close < ladder_slow_lower)
    out["ladder_price_zone"] = pd.Series(np.select([
        out["ladder_uptrend"],
        out["ladder_downtrend"],
        close.between(ladder_fast_lower, ladder_fast_upper),
        close.between(ladder_slow_lower, ladder_slow_upper),
    ], ["above_both_bands", "below_both_bands", "inside_fast_band", "inside_slow_band"], default="between_bands"), index=out.index)
    out["ladder_bias"] = pd.Series(np.select([
        out["ladder_uptrend"] & (out["ladder_fast_mid_slope_6"] > 0) & (out["ladder_slow_mid_slope_6"] > 0),
        out["ladder_downtrend"] & (out["ladder_fast_mid_slope_6"] < 0) & (out["ladder_slow_mid_slope_6"] < 0),
        close > ladder_slow_upper,
        close < ladder_slow_lower,
    ], ["strong_bullish", "strong_bearish", "bullish", "bearish"], default="neutral"), index=out.index)
    out["ladder_ema100_200_regime"] = pd.Series(np.select([
        ema_100 > ema_200,
        ema_100 < ema_200,
    ], ["ema100_above_ema200", "ema100_below_ema200"], default="unknown"), index=out.index)
    out["ladder_structure"] = pd.Series(np.select([
        out["ladder_uptrend"] & (close > ema_100) & (ema_100 > ema_200),
        out["ladder_downtrend"] & (close < ema_100) & (ema_100 < ema_200),
        out["ladder_fast_width_pct"] > out["ladder_slow_width_pct"],
    ], ["bullish_ladder_alignment", "bearish_ladder_alignment", "fast_band_expanding"], default="mixed_or_range"), index=out.index)

    out["macd"] = macd
    out["macd_signal"] = macd_signal
    out["macd_hist"] = macd - macd_signal
    out["macd_hist_slope_3"] = out["macd_hist"].diff(3)

    out["rsi"] = _rsi(close, int(params["rsi_window"]))
    out["rsi_zone"] = pd.Series(np.select([
        out["rsi"] < 30,
        out["rsi"].between(30, 45),
        out["rsi"].between(45, 55),
        out["rsi"].between(55, 70),
        out["rsi"] > 70,
    ], ["oversold", "weak", "neutral", "strong", "overbought"], default="unknown"), index=out.index)

    out["bb_mid"] = bb_mid
    out["bb_upper"] = bb_upper
    out["bb_lower"] = bb_lower
    out["bb_width_pct"] = (bb_upper - bb_lower) / close.replace(0, np.nan)
    out["bb_position"] = (close - bb_lower) / (bb_upper - bb_lower).replace(0, np.nan)

    out["atr"] = _atr(df, atr_window)
    out["atr_pct"] = out["atr"] / close.replace(0, np.nan)
    adx = _adx(df, atr_window)
    out["plus_di"] = adx["plus_di"]
    out["minus_di"] = adx["minus_di"]
    out["adx"] = adx["adx"]

    out["kama"] = _kama(close)
    out["kama_distance_pct"] = close / out["kama"].replace(0, np.nan) - 1
    out["price_above_kama"] = close > out["kama"]

    out["volatility"] = out["return_1"].rolling(window=vol_window, min_periods=vol_window).std()
    out["volatility_regime"] = _volatility_regime(out["volatility"])

    vol_mean = volume.rolling(window=volume_window, min_periods=volume_window).mean()
    vol_std = volume.rolling(window=volume_window, min_periods=volume_window).std()
    out["volume_zscore"] = (volume - vol_mean) / vol_std.replace(0, np.nan)
    out["volume_surge"] = out["volume_zscore"] > 2.0

    prior_high = high.rolling(window=breakout_window, min_periods=breakout_window).max().shift(1)
    prior_low = low.rolling(window=breakout_window, min_periods=breakout_window).min().shift(1)
    out["rolling_resistance"] = prior_high
    out["rolling_support"] = prior_low
    out["distance_to_resistance_pct"] = prior_high / close.replace(0, np.nan) - 1
    out["distance_to_support_pct"] = close / prior_low.replace(0, np.nan) - 1
    out["breakout_up"] = close > prior_high
    out["breakout_down"] = close < prior_low
    out["breakout_direction"] = pd.Series(np.select([out["breakout_up"], out["breakout_down"]], ["up", "down"], default="none"), index=out.index)

    out["trend_state"] = pd.Series(np.select([
        (ema_fast > ema_slow) & (out["macd_hist"] > 0) & (close > out["kama"]),
        (ema_fast < ema_slow) & (out["macd_hist"] < 0) & (close < out["kama"]),
        out["adx"] < 18,
    ], ["bullish", "bearish", "range"], default="mixed"), index=out.index)
    out["data_quality_state"] = pd.Series(np.where(out.get("tradable_after_gap", True), "normal", "after_gap"), index=out.index)
    return out


def generate_technical_features(config: dict) -> list[Path]:
    outputs = []
    source = config["source"]["market_csv"]
    params = config["features"]
    for timeframe in source["timeframes"]:
        for source_symbol in source["symbols"]:
            symbol = normalize_symbol(source_symbol)
            bars = pd.read_parquet(processed_bars_path(config, symbol, timeframe))
            features = compute_technical_features(bars, params)
            out = feature_path(config, symbol, timeframe)
            out.parent.mkdir(parents=True, exist_ok=True)
            features.to_parquet(out, index=False)
            outputs.append(out)
    return outputs
