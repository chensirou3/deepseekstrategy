# No-News Preparation Status

## Decision

The news/event layer is intentionally excluded from the completion target for now.
It remains isolated under `src/agent_trading_lab/events` and `data/events`, but the
main preparation run does not depend on it.

Main no-news command:

```bash
cd ~/projects/agent_trading_lab
. .venv/bin/activate
PYTHONPATH=src python scripts/run_no_news_preparation.py --config configs/full_market_no_news.toml
```

## Completed Non-News Layers

### Market Data Layer

- Source data remains read-only under `/home/chensirou/data`.
- 11 symbols x 4 timeframes are cataloged and processed.
- Outputs:
  - `data/catalog/full_market_no_news_catalog.json`
  - `data/processed/market_bars/timeframe=*/symbol=*/bars.parquet`
  - `reports/data_quality/market_quality_report.json`

Validation result:

- Processed files: 44
- Missing source files: 0
- Null cells: 0
- Duplicate timestamp rows: 0
- Bad OHLC rows: 0
- Gap metadata is present.

### Technical And Derived Feature Layer

- Outputs: `data/features/technical/timeframe=*/symbol=*/technical.parquet`
- Files: 44
- Feature groups:
  - Returns and log returns
  - SMA/EMA and slopes
  - MACD and MACD histogram slope
  - RSI and RSI zone
  - Bollinger Bands, position, width
  - ATR and ATR percent
  - +DI, -DI, ADX
  - KAMA and KAMA distance
  - Rolling support/resistance and distances
  - Breakout flags and direction
  - Volume z-score and volume surge
  - Volatility regime
  - Trend state
  - Data quality/gap state

### Multi-Timeframe Alignment

- Outputs: `data/features/aligned/base_timeframe=1h/context_timeframe=4h/symbol=*/aligned.parquet`
- Files: 11
- Alignment method: backward as-of only, preventing future context leakage.

### Labels And Evaluation Layer

- Outputs: `data/labels/future_returns/timeframe=*/symbol=*/labels.parquet`
- Files: 44
- Labels:
  - `future_return_1/3/6/12/24`
  - `future_direction_1/3/6/12/24`
  - `mfe_long_12`, `mae_long_12`
  - `mfe_short_12`, `mae_short_12`

These labels are evaluation-only and must never enter model/agent inputs during backtests.

### Portfolio And Execution Environment Layer

- Outputs:
  - `data/portfolio/initial_portfolio_snapshot.parquet`
  - `data/execution/execution_constraints.json`

Current setup:

- Research backtest mode only
- No broker or exchange connection
- Market-next-bar execution model
- Fee and slippage parameters recorded
- Shorting disabled by default

### Risk Guard Layer

- Module: `src/agent_trading_lab/risk/guard.py`
- Enforced in gap-aware baseline:
  - Max position fraction
  - No short if disabled
  - Entry blocked after gap
  - Entry blocked when row is not tradable after gap
  - ATR percent ceiling for entry
  - Cross-gap PnL can be blocked

### Gap-Aware Backtest And Audit Layer

- Module: `src/agent_trading_lab/backtest/gap_aware.py`
- Outputs:
  - `data/audit/gap_aware_decisions.parquet`
  - `data/audit/gap_aware_equity.parquet`
  - `reports/backtest/gap_aware_summary.json`

This is still a plumbing baseline, not a final strategy.

### Agent State And Schemas

- Latest no-news state: `data/state/latest_state.json`
- State symbols: 11
- `events` is intentionally `null` in this state.
- Schemas live in `src/agent_trading_lab/common/schemas.py`:
  - MarketBar
  - TechnicalFeatureRow
  - PortfolioSnapshot
  - AgentAuditLog
  - AgentState
  - SymbolAgentState
  - TradeIntent
  - RiskGuardDecision
  - ExecutionDraft

### Experiment Manifest

- Latest manifest: `reports/experiments/latest_no_news_manifest.json`
- The manifest records config hash, output paths, generated time, and confirms `news_layer_enabled=false`.

## Current Output Counts

- Processed market files: 44
- Technical feature files: 44
- 1h-to-4h aligned feature files: 11
- Future label files: 44
- State symbols: 11
- Gap-aware summary symbols: 11

## Not Included Yet

The following are deliberately excluded until the news layer is reopened:

- News title/body ingestion
- News text deduplication
- Semantic clustering
- News-to-symbol/entity extraction
- LLM event classification
- Event sentiment scoring
- News-aware AgentState inputs

## Next Non-News Step

The next logical step is to add the first no-news `Technical Agent` prototype that reads only:

- `data/state/latest_state.json`
- `data/features/aligned/.../aligned.parquet`
- risk/execution constraints

and emits a structured `TradeIntent` without touching news/event data.
