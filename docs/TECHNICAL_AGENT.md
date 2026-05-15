# No-News Technical Agent Prototype

## Purpose

This is the first no-news agent prototype. It reads the prepared `AgentState`,
uses only technical and multi-timeframe features, emits structured `TradeIntent`
records, passes them through the deterministic risk guard, and produces execution
drafts.

It does not use news/event data and does not call DeepSeek yet.

## Run

```bash
cd ~/projects/agent_trading_lab
. .venv/bin/activate
PYTHONPATH=src python scripts/run_technical_agent.py --config configs/full_market_no_news.toml --state data/state/latest_state.json
```

## Inputs

- `data/state/latest_state.json`
- `configs/full_market_no_news.toml`
- `data/execution/execution_constraints.json`
- deterministic risk settings under `[risk]`

The state currently includes:

- 1h market and technical state
- 4h context technical state
- portfolio stub
- `events = null`

## Outputs

- Rich JSONL audit: `data/audit/technical_agent_decisions.jsonl`
- Flat parquet audit: `data/audit/technical_agent_decisions.parquet`
- Execution drafts: `data/execution/technical_agent_execution_drafts.parquet`
- Human-readable report: `reports/agents/technical_agent_latest.json`

## Current Rule Logic

The prototype uses a deterministic scoring function over:

- primary and context trend state
- MACD histogram and slope
- RSI zone
- KAMA position and distance
- breakout direction
- ADX trend strength
- Bollinger position
- volatility regime
- volume surge
- data quality / gap flags

The agent emits:

- `buy` if score >= `entry_score_threshold`
- `reduce` if score <= `reduce_score_threshold`
- `hold` otherwise

Risk guard then approves or blocks the draft using:

- max position fraction
- no-short rule
- gap/tradability flags
- ATR percent ceiling

## Latest Run Summary

Latest checked run produced 11 decisions:

- buy: 3
- hold: 4
- reduce: 4
- approved execution drafts: 3

This is an interface and plumbing prototype, not a final strategy.

## DeepSeek Replacement Point

The downstream contract is already stable:

```text
AgentState -> TradeIntent -> RiskGuardDecision -> ExecutionDraft -> Audit
```

When the API key is configured, replace or wrap `RuleBasedTechnicalAgent.score_symbol`
with a DeepSeek-backed decision module while preserving the same output schema.
The model should never bypass `RiskGuardDecision`.
