#!/usr/bin/env bash
set -euo pipefail

cd /home/chensirou/projects/agent_trading_lab
mkdir -p logs/backtests reports/experiments

ts="$(date -u +%Y%m%dT%H%M%SZ)"
exp1="deepseek_v4pro_2022_${ts}_4h_9symbols_no_crypto_batch_memory"
exp2="deepseek_v4pro_2022_${ts}_4h_9symbols_no_crypto_batch_memory_longshort"

nohup env PYTHONPATH=src .venv/bin/python scripts/run_research_loop.py \
  --config configs/full_market_no_news_4h_batch_memory_no_crypto_2022.toml \
  --agent deepseek_batch_memory \
  --timeframe 4h \
  --context-timeframe 4h \
  --start 2022-01-01 \
  --end 2022-12-31 \
  --limit-rows 0 \
  --stride 1 \
  --experiment-id "$exp1" \
  --max-live-calls-per-run -1 \
  --progress-path "reports/experiments/${exp1}_progress.jsonl" \
  --progress-every 10 \
  > "logs/backtests/${exp1}.log" 2>&1 &
pid1="$!"

nohup env PYTHONPATH=src .venv/bin/python scripts/run_research_loop.py \
  --config configs/full_market_no_news_4h_batch_memory_no_crypto_longshort_2022.toml \
  --agent deepseek_batch_memory \
  --timeframe 4h \
  --context-timeframe 4h \
  --start 2022-01-01 \
  --end 2022-12-31 \
  --limit-rows 0 \
  --stride 1 \
  --experiment-id "$exp2" \
  --max-live-calls-per-run -1 \
  --progress-path "reports/experiments/${exp2}_progress.jsonl" \
  --progress-every 10 \
  > "logs/backtests/${exp2}.log" 2>&1 &
pid2="$!"

cat <<EOF
EXP1=$exp1
PID1=$pid1
EXP2=$exp2
PID2=$pid2
EOF
