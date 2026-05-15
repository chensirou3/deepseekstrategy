# Agent Replay And DeepSeek Technical Agent

## Completed in this stage

This stage splits the Technical Agent work into two compatible tracks:

1. Rule-based Technical Agent for cheap large-scale replay.
2. DeepSeek Technical Agent adapter for small-window model decision tests.

Both implement the same contract:

```text
AgentState -> TechnicalAgentProtocol.decide() -> TradeIntent -> RiskGuardDecision -> ExecutionDraft -> Audit
```

## Key files

- Protocol: `src/agent_trading_lab/agents/protocols.py`
- Agent factory: `src/agent_trading_lab/agents/factory.py`
- Rule agent: `src/agent_trading_lab/agents/technical.py`
- DeepSeek agent: `src/agent_trading_lab/agents/deepseek_technical.py`
- DeepSeek client: `src/agent_trading_lab/llm/deepseek.py`
- Replay runner: `src/agent_trading_lab/backtest/agent_replay.py`
- CLI: `scripts/run_agent_replay.py`
- CLI: `scripts/run_technical_agent.py`

## Latest validation commands

Rule agent replay on BTC/ETH recent 20 rows:

```bash
cd ~/projects/agent_trading_lab
. .venv/bin/activate
PYTHONPATH=src python scripts/run_agent_replay.py \
  --config configs/full_market_no_news.toml \
  --agent rule \
  --symbols BTCUSD,ETHUSD \
  --limit-rows 20
```

DeepSeek dry-run replay on BTC recent 3 rows:

```bash
PYTHONPATH=src python scripts/run_agent_replay.py \
  --config configs/full_market_no_news.toml \
  --agent deepseek_dry_run \
  --symbols BTCUSD \
  --limit-rows 3
```

Latest-state DeepSeek dry-run:

```bash
PYTHONPATH=src python scripts/run_technical_agent.py \
  --config configs/full_market_no_news.toml \
  --state data/state/latest_state.json \
  --agent deepseek_dry_run
```

## Outputs

Replay outputs:

- `data/audit/agent_replay_rule_latest.parquet`
- `reports/backtest/agent_replay_rule_summary.json`
- `data/audit/agent_replay_deepseek_dry_run_latest.parquet`
- `reports/backtest/agent_replay_deepseek_dry_run_summary.json`

Latest-state outputs:

- `data/audit/technical_agent_decisions.jsonl`
- `data/audit/technical_agent_decisions.parquet`
- `data/execution/technical_agent_execution_drafts.parquet`
- `reports/agents/technical_agent_latest.json`

## Important limitation

`agent_replay` is currently signal replay, not full portfolio simulation. It uses
future labels only after the decision to estimate one-step signal outcome. Labels
are not included in `AgentState` and are not visible to the agent.

## Real DeepSeek test

After setting the key securely:

```bash
cd ~/projects/agent_trading_lab
cp .env.example .env
chmod 600 .env
# edit .env and set DEEPSEEK_API_KEY
```

Run only a tiny sample first:

```bash
. .venv/bin/activate
PYTHONPATH=src python scripts/run_agent_replay.py \
  --config configs/full_market_no_news.toml \
  --agent deepseek \
  --symbols BTCUSD \
  --limit-rows 1
```

Then inspect:

- `data/audit/agent_replay_deepseek_latest.parquet`
- `reports/backtest/agent_replay_deepseek_summary.json`

Do not run full-history DeepSeek replay until caching, retry handling, and cost
limits are added.
