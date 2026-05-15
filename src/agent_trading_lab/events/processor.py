from __future__ import annotations

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

from agent_trading_lab.common.config import resolve_project_path
from agent_trading_lab.common.market_schema import normalize_symbol
from agent_trading_lab.data.clean_market import processed_bars_path


def _event_outputs(config: dict) -> tuple[Path, Path, Path, Path]:
    out = config["outputs"]
    processed_dir = resolve_project_path(out.get("event_processed_dir", "data/events/processed"))
    feature_dir = resolve_project_path(out.get("event_feature_dir", "data/events/features"))
    aligned_dir = resolve_project_path(out.get("event_aligned_dir", "data/events/aligned"))
    catalog_path = resolve_project_path(out.get("event_catalog_path", "data/events/catalog/event_catalog.json"))
    return processed_dir, feature_dir, aligned_dir, catalog_path


def _hash_id(*parts: object) -> str:
    raw = "|".join("" if p is None else str(p) for p in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _date_col(df: pd.DataFrame) -> str:
    for candidate in ["date", "Date", "timestamp", "published_at", "Unnamed: 0"]:
        if candidate in df.columns:
            return candidate
    return df.columns[0]


def _parse_date_series(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce")


def build_normalized_events(config: dict) -> pd.DataFrame:
    raw_root = Path(config.get("source", {}).get("events", {}).get("root", "/home/chensirou/data/research_factory/raw"))
    event_path = raw_root / "events.csv"
    records: list[dict] = []
    if event_path.exists():
        df = _read_csv(event_path)
        col = _date_col(df)
        for published_at in _parse_date_series(df[col]).dropna().drop_duplicates().sort_values():
            title = "Scheduled market event"
            event_type = "calendar"
            source = str(event_path)
            event_id = _hash_id(source, published_at.isoformat(), title)
            records.append({
                "event_id": event_id,
                "published_at": published_at,
                "source": source,
                "title": title,
                "content": None,
                "related_symbols": "GLOBAL",
                "event_type": event_type,
                "sentiment": "uncertain",
                "importance": 0.5,
                "dedupe_key": _hash_id(published_at.date(), title, event_type),
                "cluster_id": _hash_id(published_at.date(), event_type),
            })
    events = pd.DataFrame.from_records(records)
    if events.empty:
        events = pd.DataFrame(columns=[
            "event_id", "published_at", "source", "title", "content", "related_symbols",
            "event_type", "sentiment", "importance", "dedupe_key", "cluster_id",
        ])
    events = events.drop_duplicates(subset=["dedupe_key"]).sort_values("published_at").reset_index(drop=True)
    return events


def build_daily_event_context(config: dict) -> pd.DataFrame:
    raw_root = Path(config.get("source", {}).get("events", {}).get("root", "/home/chensirou/data/research_factory/raw"))
    frames: list[pd.DataFrame] = []

    sentiment = raw_root / "sentiment.csv"
    if sentiment.exists():
        df = _read_csv(sentiment)
        date_col = _date_col(df)
        df["published_at"] = _parse_date_series(df[date_col])
        keep = ["published_at"]
        renames = {}
        if "sentiment_score" in df.columns:
            keep.append("sentiment_score")
            renames["sentiment_score"] = "global_sentiment_score"
        if "retail_volume_ratio" in df.columns:
            keep.append("retail_volume_ratio")
            renames["retail_volume_ratio"] = "global_retail_volume_ratio"
        frames.append(df[keep].rename(columns=renames))

    spy_frames = []
    for name in ["sentiment_SPY_2018-01-01_2023-12-31.csv", "sentiment_SPY_2024-01-01_2025-12-31.csv"]:
        path = raw_root / name
        if path.exists():
            df = _read_csv(path)
            date_col = _date_col(df)
            df["published_at"] = _parse_date_series(df[date_col])
            if "sentiment_signal" in df.columns:
                spy_frames.append(df[["published_at", "sentiment_signal"]].rename(columns={"sentiment_signal": "spy_sentiment_signal"}))
    if spy_frames:
        frames.append(pd.concat(spy_frames, ignore_index=True))

    macro = raw_root / "macro_indicators.csv"
    if macro.exists():
        df = _read_csv(macro)
        date_col = _date_col(df)
        df["published_at"] = _parse_date_series(df[date_col])
        keep = ["published_at"] + [c for c in ["interest_rate", "gdp_growth"] if c in df.columns]
        frames.append(df[keep].rename(columns={"interest_rate": "macro_interest_rate", "gdp_growth": "macro_gdp_growth"}))

    econ = raw_root / "economic_indicators.csv"
    if econ.exists():
        df = _read_csv(econ)
        date_col = _date_col(df)
        df["published_at"] = _parse_date_series(df[date_col])
        keep = ["published_at"] + [c for c in df.columns if c not in {date_col, "published_at", "Unnamed: 0"}]
        frames.append(df[keep].rename(columns={c: f"econ_{c}" for c in keep if c != "published_at"}))

    if not frames:
        return pd.DataFrame(columns=["published_at"])

    context = frames[0].dropna(subset=["published_at"]).sort_values("published_at")
    for frame in frames[1:]:
        frame = frame.dropna(subset=["published_at"]).sort_values("published_at")
        context = pd.merge(context, frame, on="published_at", how="outer")
    context = context.sort_values("published_at").groupby("published_at", as_index=False).last()
    ffill_columns = [c for c in context.columns if c.startswith("macro_") or c.startswith("econ_")]
    if ffill_columns:
        context[ffill_columns] = context[ffill_columns].ffill()
    return context


def _event_count_features(timestamps: pd.Series, events: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(timestamps, utc=True).to_numpy(dtype="datetime64[ns]")
    if events.empty:
        return pd.DataFrame({
            "event_count_1d": np.zeros(len(ts), dtype=np.int32),
            "event_count_7d": np.zeros(len(ts), dtype=np.int32),
            "days_since_latest_event": np.full(len(ts), np.nan),
            "latest_event_type": pd.Series([None] * len(ts), dtype="object"),
            "latest_event_importance": np.full(len(ts), np.nan),
        })
    ev = events.sort_values("published_at").reset_index(drop=True)
    event_times = pd.to_datetime(ev["published_at"], utc=True).to_numpy(dtype="datetime64[ns]")
    right = np.searchsorted(event_times, ts, side="right")
    count_1d = right - np.searchsorted(event_times, ts - np.timedelta64(1, "D"), side="left")
    count_7d = right - np.searchsorted(event_times, ts - np.timedelta64(7, "D"), side="left")
    latest_idx = right - 1
    has_event = latest_idx >= 0
    latest_type = np.array([None] * len(ts), dtype=object)
    latest_importance = np.full(len(ts), np.nan)
    days_since = np.full(len(ts), np.nan)
    if has_event.any():
        idx = latest_idx[has_event]
        latest_type[has_event] = ev["event_type"].to_numpy(dtype=object)[idx]
        latest_importance[has_event] = ev["importance"].astype(float).to_numpy()[idx]
        days_since[has_event] = ((ts[has_event] - event_times[idx]) / np.timedelta64(1, "D")).astype(float)
    return pd.DataFrame({
        "event_count_1d": count_1d.astype(np.int32),
        "event_count_7d": count_7d.astype(np.int32),
        "days_since_latest_event": days_since,
        "latest_event_type": latest_type,
        "latest_event_importance": latest_importance,
    })


def event_aligned_path(config: dict, symbol: str, timeframe: str) -> Path:
    _, _, aligned_dir, _ = _event_outputs(config)
    return aligned_dir / f"timeframe={timeframe}" / f"symbol={symbol}" / "event_context.parquet"


def process_event_layer(config: dict) -> dict[str, Path]:
    processed_dir, feature_dir, _, catalog_path = _event_outputs(config)
    processed_dir.mkdir(parents=True, exist_ok=True)
    feature_dir.mkdir(parents=True, exist_ok=True)
    catalog_path.parent.mkdir(parents=True, exist_ok=True)

    events = build_normalized_events(config)
    daily = build_daily_event_context(config)
    events_path = processed_dir / "events.parquet"
    daily_path = feature_dir / "daily_context.parquet"
    events.to_parquet(events_path, index=False)
    daily.to_parquet(daily_path, index=False)

    source = config["source"]["market_csv"]
    aligned_paths: list[str] = []
    daily_sorted = daily.dropna(subset=["published_at"]).sort_values("published_at") if not daily.empty else daily
    for timeframe in source["timeframes"]:
        for source_symbol in source["symbols"]:
            symbol = normalize_symbol(source_symbol)
            bars = pd.read_parquet(processed_bars_path(config, symbol, timeframe)).sort_values("timestamp")
            out = bars[["timestamp", "symbol", "timeframe"]].copy()
            count_features = _event_count_features(out["timestamp"], events)
            out = pd.concat([out.reset_index(drop=True), count_features.reset_index(drop=True)], axis=1)
            if not daily_sorted.empty:
                out = pd.merge_asof(
                    out.sort_values("timestamp"),
                    daily_sorted.sort_values("published_at"),
                    left_on="timestamp",
                    right_on="published_at",
                    direction="backward",
                ).rename(columns={"published_at": "event_context_asof"})
            dest = event_aligned_path(config, symbol, timeframe)
            dest.parent.mkdir(parents=True, exist_ok=True)
            out.to_parquet(dest, index=False)
            aligned_paths.append(str(dest))

    raw_root = Path(config.get("source", {}).get("events", {}).get("root", ""))
    catalog = {
        "raw_root": str(raw_root),
        "events_rows": int(len(events)),
        "daily_context_rows": int(len(daily)),
        "aligned_files": len(aligned_paths),
        "event_time_min": events["published_at"].min().isoformat() if not events.empty else None,
        "event_time_max": events["published_at"].max().isoformat() if not events.empty else None,
        "daily_context_time_min": daily["published_at"].min().isoformat() if not daily.empty else None,
        "daily_context_time_max": daily["published_at"].max().isoformat() if not daily.empty else None,
        "source_files": config.get("source", {}).get("events", {}).get("files", []),
        "note": "Local event/sentiment/macro layer. Full news ingestion requires an external news source.",
    }
    catalog_path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    return {
        "events": events_path,
        "daily_context": daily_path,
        "catalog": catalog_path,
    }
