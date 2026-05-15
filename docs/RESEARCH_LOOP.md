# No-news research loop

This stage connects the prepared no-news data stack into a full research test loop:

1. aligned market and technical feature rows are loaded by historical timestamp;
2. future labels are kept out of the agent input and used only after decisions;
3. a technical agent emits trade intents;
4. the deterministic risk guard approves, blocks, or reduces exposure;
5. an execution draft is converted into portfolio position fractions;
6. one-bar-forward returns, slippage, fees, turnover, equity, drawdown, and symbol contribution are recorded;
7. decisions, positions, equity curve, summary, and experiment manifest are written for audit.

This is still a research backtest, not a live execution system. The news/event layer is intentionally disabled in this version.

## Smoke test

```bash
cd ~/projects/agent_trading_lab
. .venv/bin/activate
PYTHONPATH=src python scripts/run_research_loop.py --config configs/full_market_no_news.toml --agent rule --symbols BTCUSD,ETHUSD --limit-rows 200 --experiment-id smoke_rule_crypto_1h
```

## Broad no-news test

```bash
PYTHONPATH=src python scripts/run_research_loop.py --config configs/full_market_no_news.toml --agent rule --limit-rows 5000 --experiment-id no_news_rule_1h_11symbols_5000
```

## DeepSeek dry-run path

```bash
PYTHONPATH=src python scripts/run_research_loop.py --config configs/full_market_no_news.toml --agent deepseek_dry_run --symbols BTCUSD --limit-rows 20 --experiment-id smoke_deepseek_dry_run
```


## DeepSeek live path

Before using this path, put the key in `.env`; do not put it in config or source files.

```bash
PYTHONPATH=src python scripts/run_research_loop.py --config configs/full_market_no_news.toml --agent deepseek --symbols BTCUSD --limit-rows 1 --experiment-id deepseek_live_probe_btcusd_1h_1
```

The default live-call budget is 5 per run, and responses are cached in `data/cache/deepseek`.

## Outputs

For an experiment id such as `no_news_rule_1h_11symbols_5000`, outputs are written to:

- `data/audit/no_news_rule_1h_11symbols_5000_decisions.parquet`
- `data/audit/no_news_rule_1h_11symbols_5000_equity.parquet`
- `data/audit/no_news_rule_1h_11symbols_5000_positions.parquet`
- `reports/backtest/no_news_rule_1h_11symbols_5000_summary.json`
- `reports/experiments/no_news_rule_1h_11symbols_5000.json`
- `reports/experiments/research_loop_latest.json`

## Important constraints

- Agent inputs contain only current and past market/technical state.
- `future_return_1` is used after the decision for scoring PnL only.
- Costs are approximated as `turnover * (fee_bps + slippage_bps)`.
- Position sizes are portfolio equity fractions.
- Portfolio exposure is capped by `risk.max_total_exposure_fraction`.
