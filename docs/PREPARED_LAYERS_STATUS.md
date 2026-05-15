# Prepared Layers Status

## Scope

This document describes the current state of the phase-1 preparation layers.
It is a preparation foundation, not a live trading system.

## Market Data Layer

Status: complete for the existing local market CSV universe.

Coverage:

- 11 symbols: AUDUSD, BTCUSD, ETHUSD, EURUSD, GBPUSD, NZDUSD, USDCAD, USDCHF, USDJPY, XAGUSD, XAUUSD
- 4 timeframes: 15min, 30min, 1h, 4h
- 44 processed parquet files
- 7,224,662 source rows

Outputs:

- `data/catalog/full_market_catalog.json`
- `data/processed/market_bars/timeframe=*/symbol=*/bars.parquet`
- `reports/data_quality/market_quality_report.json`

Quality checks:

- Missing source files: 0
- Null cells: 0
- Duplicate timestamp rows: 0
- Bad OHLC rows: 0
- Gap metadata added: `gap_from_previous_seconds`, `is_gap_from_previous`, `tradable_after_gap`

## Technical Indicator And Derived Feature Layer

Status: complete as a phase-1 experimental feature layer.

Outputs:

- `data/features/technical/timeframe=*/symbol=*/technical.parquet`
- `data/features/aligned/base_timeframe=1h/context_timeframe=4h/symbol=*/aligned.parquet`

Feature groups:

- Returns: simple returns, log returns, rolling return z-score
- Trend: SMA, EMA, EMA slopes, MACD, MACD slope
- Momentum: RSI, RSI zone
- Volatility: Bollinger Bands, Bollinger position/width, ATR, ATR percent, rolling volatility, volatility regime
- Directional movement: +DI, -DI, ADX
- Adaptive trend: KAMA, KAMA distance, price-above-KAMA flag
- Volume: volume z-score, volume surge flag
- Structure: rolling support/resistance, distance to support/resistance, breakout up/down/direction
- Regime labels: trend_state, volatility_regime, rsi_zone, data_quality_state
- Gap awareness: all feature rows retain source gap metadata

Leakage controls:

- Rolling support/resistance is shifted by one bar.
- Multi-timeframe context uses backward as-of alignment only.
- Feature rows are timestamped at the bar close and should be traded no earlier than the next bar in backtests.

## News And Event Data Layer

Status: production-ready structure and local event/sentiment/macro ingestion are complete. Full news ingestion still requires an external news source.

Current local sources:

- `/home/chensirou/data/research_factory/raw/events.csv`
- `/home/chensirou/data/research_factory/raw/sentiment.csv`
- `/home/chensirou/data/research_factory/raw/sentiment_SPY_2018-01-01_2023-12-31.csv`
- `/home/chensirou/data/research_factory/raw/sentiment_SPY_2024-01-01_2025-12-31.csv`
- `/home/chensirou/data/research_factory/raw/macro_indicators.csv`
- `/home/chensirou/data/research_factory/raw/economic_indicators.csv`

Outputs:

- `data/events/processed/events.parquet`
- `data/events/features/daily_context.parquet`
- `data/events/aligned/timeframe=*/symbol=*/event_context.parquet`
- `data/events/catalog/event_catalog.json`

Current event layer coverage:

- Normalized event rows: 21
- Daily sentiment/macro/economic context rows: 3653
- Market-aligned event context files: 44

Implemented logic:

- Event ID generation
- Deduplication key
- Cluster ID placeholder
- Event type and importance fields
- Daily context construction
- Macro/economic forward-fill after publication
- Backward as-of alignment to market bars
- Rolling 1-day and 7-day event counts
- Latest known event age and importance

Not yet possible without external data:

- Real news title/body ingestion
- News deduplication by text similarity
- News clustering by semantic embeddings
- Symbol/sector entity extraction from news text
- LLM-based event classification and sentiment labeling

## Agent State Layer

Status: complete as phase-1 state sample.

Output:

- `data/state/latest_state.json`

Contents per symbol:

- 1h market state
- 1h technical features
- 4h context technical features
- Event/sentiment/macro context
- Portfolio stub

## Run Command

```bash
cd ~/projects/agent_trading_lab
. .venv/bin/activate
PYTHONPATH=src python scripts/run_full_preparation.py --config configs/full_market_all_timeframes.toml
```

## Remaining Work Before Agent Trading Experiments

- Define formal `AgentState` pydantic schema.
- Add experiment versioning for feature parameter sets.
- Add gap-aware backtest execution rules.
- Add external news provider adapter when the news source is chosen.
- Add DeepSeek model wrapper after `DEEPSEEK_API_KEY` is configured securely.
