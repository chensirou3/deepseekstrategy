# DeepSeek Setup

Do not paste API keys into source files, configs, reports, or audit logs.

Preferred setup for later model tests:

```bash
cd ~/projects/agent_trading_lab
cp .env.example .env
chmod 600 .env
# edit .env and set DEEPSEEK_API_KEY
```

Alternative one-session setup:

```bash
export DEEPSEEK_API_KEY="..."
export DEEPSEEK_BASE_URL="https://api.deepseek.com"
export DEEPSEEK_MODEL="deepseek-chat"
```

Rules:

- `.env` is gitignored.
- Model wrappers should read keys only from environment variables.
- Never write keys into `data/audit`, `reports`, or state snapshots.
- Store only model name, latency, token counts, and request IDs in audit records.

## Current live-test guardrails

The no-news config has a protected live-test default:

- `model.deepseek.cache_enabled = true`
- `model.deepseek.cache_dir = "data/cache/deepseek"`
- `model.deepseek.max_live_calls_per_run = 5`

`--agent deepseek` means real API mode. If `DEEPSEEK_API_KEY` is missing, the command fails immediately.

`--agent deepseek_dry_run` means no API call. It uses the rule-based technical agent as a contract test path.

Recommended first live probe after `.env` is configured:

```bash
cd ~/projects/agent_trading_lab
. .venv/bin/activate
PYTHONPATH=src python scripts/run_research_loop.py   --config configs/full_market_no_news.toml   --agent deepseek   --symbols BTCUSD   --limit-rows 1   --experiment-id deepseek_live_probe_btcusd_1h_1
```

Then inspect:

```bash
cat reports/backtest/deepseek_live_probe_btcusd_1h_1_summary.json
```

Only increase `limit-rows`, symbols, or `max_live_calls_per_run` after this probe succeeds.
