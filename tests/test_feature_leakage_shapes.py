import pandas as pd

from agent_trading_lab.features.technical import compute_technical_features


def test_breakout_uses_prior_window():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=25, freq="h", tz="UTC"),
        "symbol": ["TEST"] * 25,
        "timeframe": ["1h"] * 25,
        "open": list(range(1, 26)),
        "high": list(range(1, 26)),
        "low": list(range(1, 26)),
        "close": list(range(1, 26)),
        "volume": [100] * 25,
    })
    params = {
        "ema_fast": 3,
        "ema_slow": 5,
        "macd_signal": 3,
        "rsi_window": 3,
        "bb_window": 5,
        "bb_std": 2.0,
        "atr_window": 3,
        "volatility_window": 3,
        "volume_zscore_window": 3,
        "breakout_window": 20,
    }
    out = compute_technical_features(df, params)
    assert bool(out.loc[20, "breakout_up"])
