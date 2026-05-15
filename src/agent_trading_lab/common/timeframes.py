from __future__ import annotations

import pandas as pd


def timeframe_to_timedelta(timeframe: str) -> pd.Timedelta:
    tf = timeframe.strip().lower()
    if tf.endswith("min"):
        return pd.Timedelta(minutes=int(tf[:-3]))
    if tf.endswith("m"):
        return pd.Timedelta(minutes=int(tf[:-1]))
    if tf.endswith("h"):
        return pd.Timedelta(hours=int(tf[:-1]))
    if tf.endswith("d"):
        return pd.Timedelta(days=int(tf[:-1]))
    raise ValueError(f"Unsupported timeframe: {timeframe}")
