# Phase 1 Schemas

The code-level schema definitions live in `src/agent_trading_lab/common/schemas.py`.

## MarketBar

Required fields: `timestamp`, `symbol`, `timeframe`, `open`, `high`, `low`, `close`, `volume`, `source`.
Optional fields: `spread`, `spread_mean`, `quality_flag`.

## TechnicalFeatureRow

Required identity fields: `timestamp`, `symbol`, `timeframe`.
Core feature fields: returns, EMA, MACD, RSI, Bollinger Bands, ATR, volatility, volume z-score, breakout flags.

## NewsEvent

Reserved for phase 2. Required fields: `event_id`, `published_at`, `source`, `title`.
Optional fields: `content`, `related_symbols`, `event_type`, `sentiment`, `importance`, `cluster_id`.

## PortfolioSnapshot

Reserved for paper/live execution. Required fields: `timestamp`, `cash`, `total_equity`.
Optional position fields: `position_symbol`, `position_size`, `avg_entry_price`, PnL, leverage, margin.

## AgentAuditLog

Required fields: `timestamp`, `experiment_id`, `agent_name`, `input_snapshot_id`, `output_decision`, `action_taken`.
Optional fields: confidence, risk block reason, realized outcome.
