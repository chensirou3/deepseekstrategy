#!/usr/bin/env bash
set -euo pipefail
cd /home/chensirou/projects/agent_trading_lab
mkdir -p logs
for tf in 15min 30min 1h 4h; do
  prefix="reasoner_full_no_news_${tf}_11symbols_5000_w4"
  nohup bash -lc ". .venv/bin/activate && PYTHONPATH=src python scripts/run_deepseek_parallel_research.py --config configs/full_market_no_news.toml --run-prefix ${prefix} --timeframes ${tf} --rows-per-symbol 5000 --batch-size 10 --workers 4 --max-live-calls-per-run 10 --resume" > "logs/${prefix}.log" 2>&1 < /dev/null &
  echo "started ${prefix} pid=$!"
done
